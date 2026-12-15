"""
预训练脚本 — 展示完整训练管线：
   1. 数据加载 + tokenize + block 切分
   2. 模型初始化
   3. AMP + 梯度累积 + LR 调度 + 断点续训
   4. Checkpoint 保存
   5. DDP 分布式训练（torchrun 一行启动）

用法:
  # 0 数据（统一工业格式，两轨共用核心库管线 data_tools/pretrain/run_pipeline.py 的产物）:
  python data_tools/pretrain/run_pipeline.py \
      --sources wiki --tokenizer bbpe \
      --tokenizer-path checkpoints/bbpe_24k \
      --output-prefix data/processed/wiki_zh

  # 单卡（--data 传 .bin/.idx 前缀，自动识别 mmap 格式；
  #      也可以传 .txt 文本，小数据场景自动走 HF datasets）
  python manual/pretrain.py --model manual/configs/nano.yaml --data data/processed/wiki_zh
  python manual/pretrain.py --model manual/configs/nano.yaml --data ./data.txt --resume ./checkpoints/step_1000.pt

  # 训练超参默认值来自同一 YAML（training/lr/advanced 段），CLI 可覆盖
  python manual/pretrain.py --model manual/configs/nano.yaml --data ./data.txt --lr 5e-4 --epochs 2

  # 观测模式: 默认 tqdm 进度条（仅主进程渲染）；--no-pbar 切回日志式
  # （每 log_interval 步一行，适合输出重定向/无人值守）
  python manual/pretrain.py --model manual/configs/nano.yaml --data data/nano/pretrain/train

  # 多卡 DDP（单机 4 卡示例）
  torchrun --nproc_per_node=4 manual/pretrain.py \
      --model manual/configs/lite.yaml --data ./data.txt --output_dir ./checkpoints

  # 多卡 + torch.compile（Ampere+ GPU 额外加速 ~30%）
  torchrun --nproc_per_node=4 manual/pretrain.py \
      --model manual/configs/lite.yaml --data ./data --compile

  # 注: 0.6B 不走手写轨，由工业轨训练 (industrial/: Megatron 预训练 + HF 微调/对齐)
  #     手写轨覆盖 Nano 40M / Lite 87M / Pro 126M
"""

# 标准训练循环 6 环节: 数据 (tokenize_and_group) → 模型 → 优化器 (AdamW) →
# LR 调度 → AMP + 梯度累积 + clip → checkpoint / wandb。

import argparse
import math
import os
import sys
import time
from contextlib import nullcontext
from itertools import islice
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

try:
    import wandb
except ImportError:
    wandb = None
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP  # noqa: N817  (framework 约定缩写)
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from gleamlm.data.dataset import tokenize_and_group
from gleamlm.models.attention_variants import AliBiGQA, NoPEGQA, SlidingWindowGQA
from gleamlm.models.model import GQA, MLP, GleamLMModel, MoE
from gleamlm.tokenizer.tokenizer import BBPETokenizer
from gleamlm.trainer.base_trainer import (
    accumulation_window,
    build_optimizer_param_groups,
    ddp_cleanup,
    ddp_setup,
    evaluate,
    is_main_process,
    set_seed,
)
from gleamlm.trainer.schedulers import get_lr_cosine, get_lr_wsd
from gleamlm.utils.config import DEFAULT_TOKENIZER_PATH, ModelConfig, load_config
from gleamlm.utils.meter import MetricWindow
from gleamlm.utils.metrics import emit_metric
from gleamlm.utils.torch_utils import safe_autocast

# 变体注册表: CLI string → class
ATTN_REGISTRY = {"gqa": GQA, "nope": NoPEGQA, "alibi": AliBiGQA, "sliding": SlidingWindowGQA}
FFN_REGISTRY = {"mlp": MLP, "moe": MoE}


# ddp_setup / ddp_cleanup / is_main_process 见 gleamlm/trainer/base_trainer.py。


def _resume_position(ckpt: dict[str, Any], epoch_size: int, global_batch: int) -> tuple[int, int]:
    """返回当前轮要跳过的批数和跨轮累计样本数。"""
    if "epoch_consumed_samples" not in ckpt:
        # 旧版 consumed_train_samples 仅累计单卡名义批量，不能用于定位。
        # 按原数据、批量和并行规模从可靠的轮内 batch 重建。
        batch = int(ckpt.get("batch", 0))
        total = int(ckpt.get("epoch", 0)) * epoch_size + min(batch * global_batch, epoch_size)
        return batch, total

    offset = int(ckpt["epoch_consumed_samples"])
    saved_size = int(ckpt["epoch_size"])
    total = int(ckpt["consumed_train_samples"])
    if offset == saved_size:
        # 上轮最后一批可能不足整批，仍需跳过整轮。
        return math.ceil(epoch_size / global_batch), total
    if not 0 <= offset < epoch_size or offset % global_batch:
        raise ValueError(
            f"无法精确续训：轮内偏移 {offset} 与本轮样本数 {epoch_size}、"
            f"全局微批大小 {global_batch} 不匹配，请检查数据、batch_size 和并行规模"
        )
    return offset // global_batch, total


def _build_validation_loader(
    args: argparse.Namespace, tokenizer: BBPETokenizer, max_seq_len: int
) -> DataLoader | None:
    """仅主进程顺序读取验证集，保证不同并行规模下抽查相同的样本。"""
    if not args.val_data or not is_main_process():
        return None
    dataset = tokenize_and_group(args.val_data, tokenizer, max_seq_len)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )
    print(f"Val dataset: {len(dataset)} samples, {len(loader)} batches")
    return loader


def train(args, model_cfg: ModelConfig):
    if dist.is_initialized():
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        local_rank = 0

    if is_main_process():
        print(
            f"Device: {device}  (world_size={dist.get_world_size() if dist.is_initialized() else 1})"
        )

    # GPU 性能开关: cudnn.benchmark 自动选最优卷积算法；
    # TF32 matmul (19 位尾数) 精度略降但速度 ~2×，训练 loss 不受影响。
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        if is_main_process():
            gpu_name = torch.cuda.get_device_name(local_rank)
            props = torch.cuda.get_device_properties(local_rank)
            mem_gb = getattr(props, "total_memory", getattr(props, "total_mem", 0)) / 1e9
            print(f"GPU: {gpu_name}  Memory: {mem_gb:.1f}GB")

    tokenizer = BBPETokenizer.load(args.tokenizer_path or DEFAULT_TOKENIZER_PATH)
    if is_main_process():
        print(f"Tokenizer vocab: {tokenizer.get_vocab_size()}")

    model = GleamLMModel(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=model_cfg.d_model,
        num_layers=model_cfg.num_layers,
        num_heads=model_cfg.num_heads,
        num_kv_heads=model_cfg.num_kv_heads,
        d_ff=model_cfg.d_ff or int(8 / 3 * model_cfg.d_model),
        max_seq_len=model_cfg.max_seq_len,
        dropout=model_cfg.dropout,
        pad_token_id=tokenizer.pad_id,
        tie_weights=model_cfg.tie_weights,
        use_flash_attn=model_cfg.use_flash_attn,
        use_gradient_checkpointing=model_cfg.use_gradient_checkpointing,
        attn_variant=ATTN_REGISTRY[model_cfg.attn_type],
        ffn_variant=FFN_REGISTRY[model_cfg.ffn_type],
        num_experts=model_cfg.num_experts,
        top_k=model_cfg.top_k,
        rope_scale=model_cfg.rope_scale,
        rope_factor=model_cfg.rope_factor,
        rope_theta=model_cfg.rope_theta,
        layer_configs=model_cfg.layer_configs,
    ).to(device)

    # torch.compile: 把 Python forward 编译成 Triton 内核，融合算子减少 launch 开销；
    # 需要 Ampere+ (SM80+)，不支持的 GPU 静默退回原模式。
    # 注意: 不用 reduce-overhead (CUDA Graph) — tie_weights + 梯度累积会触发
    # "accessing tensor output of CUDAGraphs" 崩溃；mode=default 无此问题。
    if args.compile and device.type == "cuda":
        if is_main_process():
            print("Compiling model with torch.compile (mode=default)...")
        model = torch.compile(model, mode="default")

    # 顺序: compile 之后 DDP —— compile 对 parameters() 透明；
    # bucket_cap_mb 是梯度 all-reduce 的桶大小 (默认 25MB)；
    # find_unused_parameters=False 省通信 (模型无 unused 参数)。
    if dist.is_initialized():
        model = DDP(
            model,
            device_ids=[local_rank],
            bucket_cap_mb=args.ddp_bucket_mb,
            find_unused_parameters=False,
        )
        raw_model = model.module
    else:
        raw_model = model

    if is_main_process():
        total = sum(p.numel() for p in raw_model.parameters())
        print(f"Model: {total / 1e6:.2f}M params")
        if wandb is not None:
            wandb.init(
                project=args.wandb_project or "gleamlm",
                name=args.wandb_run_name
                or f"pretrain_{model_cfg.d_model}d_{model_cfg.num_layers}l",
                config=vars(args),
            )

    # DistributedSampler 按 rank 切分数据 (DDP 本身不处理数据分布!)；
    # set_epoch 每 epoch 重新 shuffle；num_workers 掩盖 CPU 预处理瓶颈。
    # 确定性采样（对齐 nanotron）: 单机/多卡统一用 DistributedSampler，
    # 固定 seed + set_epoch 保证重建采样序列确定 → 断点续训可精确回到断点。
    dataset = tokenize_and_group(args.data, tokenizer, model_cfg.max_seq_len)
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )
    if is_main_process():
        print(f"Dataset: {len(dataset)} samples, {len(loader)} batches/epoch")

    # 验证集（可选）
    val_loader = _build_validation_loader(args, tokenizer, model_cfg.max_seq_len)
    val_interval = args.eval_interval  # 验证间隔 = YAML eval_interval (默认 500)

    # TensorBoard（可选）
    writer = None
    if is_main_process() and args.tensorboard and SummaryWriter is not None:
        log_dir = os.path.join(args.output_dir, "runs")
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir)
        print(f"TensorBoard: tensorboard --logdir {log_dir}")

    # AdamW: weight decay 从梯度里拿出来单独做 (w *= 1-lr·λ)，不污染动量；
    # betas=(0.9,0.95): β2 更小让二阶动量更快适应大模型的高梯度方差；
    # weight_decay=0.1 是 1B 以下模型的经验区间。
    # wd 分组（SmolLM3/Megatron 一致）: embedding + norm 不加 wd，
    # 其余矩阵权重正常衰减 —— 提升训练稳定性且对齐工业实践。
    optimizer = torch.optim.AdamW(
        build_optimizer_param_groups(raw_model, args.weight_decay),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,  # 作为分组默认值，组内已覆写
    )
    # GradScaler: 解决 FP16 梯度 underflow (BF16 训练时 disabled)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    # checkpoint 必须含 model + optimizer + scaler + step:
    # 只存权重会重置 LR 调度 / Adam 动量 / scaler 状态，续训 loss 会跳。
    start_step = 0
    start_epoch = 0
    start_batch = 0
    consumed_train_samples = 0
    epoch_size = len(sampler) * world_size  # 含 DistributedSampler 补齐的样本
    global_batch = args.batch_size * world_size
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        sd = ckpt.get("model_state_dict") or ckpt.get("model") or ckpt
        if isinstance(sd, dict) and any(k.startswith("module.") for k in sd):
            sd = {k[len("module.") :]: v for k, v in sd.items()}
        raw_model.load_state_dict(sd, strict=True)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_step = ckpt.get("step", 0)
        start_epoch = ckpt.get("epoch", 0)
        start_batch, consumed_train_samples = _resume_position(ckpt, epoch_size, global_batch)
        if start_batch == len(loader) and start_batch > 0:
            # 已完成的轮无需重新读完整个 DataLoader。
            start_epoch += 1
            start_batch = 0
        if is_main_process():
            print(f"Resumed from step {start_step} (epoch {start_epoch}, batch {start_batch})")

    # step 以 optimizer step 计 (micro-batch / accumulate)，与 sft/dpo 的 global_step 对齐
    total_steps = args.epochs * math.ceil(len(loader) / args.accumulate)
    step = start_step
    # 监控累积器: 吞吐 / 显存 / 窗口 loss 均值 / 窗口 grad_norm max。
    # 口径与实现见 gleamlm/utils/meter.py —— 7 个训练脚本共用同一份,
    # 不再各自内联（此前各写一遍，口径只能靠人工对齐）。
    win = MetricWindow(device, local_rank)
    best_val_loss = float("inf")
    raw_model.train()

    # 观测模式: 默认 tqdm 进度条（optimizer step 粒度、跨 epoch 连续、
    # initial=断点步数，resume 后位置精确）；--no-pbar → 日志式输出。
    # 进度条仅主进程渲染（多卡从进程静默，与旧 base_trainer 同策略）；
    # mininterval 节流重绘频率，避免交互终端刷屏/重定向被 \r 污染。
    pbar = None
    # GPU 显存缓存: set_postfix 每步引用，但查询较重（NVML 缺失时起
    # nvidia-smi 子进程）→ 每 log_interval 步刷新一次；此处先查一次让
    # 第 1 步即有真实值
    if args.pbar and is_main_process():
        pbar = tqdm(total=total_steps, initial=step, desc="pretrain", mininterval=5, unit="step")
        win.refresh_gpu()  # 非 CUDA 设备内部直接返回 0，不会起子进程

    if is_main_process():
        os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.perf_counter()
        sampler.set_epoch(epoch)
        # 已保存的 step 均在 optimizer 更新之后，恢复时从一个新累积组开始。
        skip = start_batch if epoch == start_epoch else 0
        epoch_consumed = min(skip * global_batch, epoch_size)
        batch_iter = islice(enumerate(loader), skip, None)
        for batch_idx, batch in batch_iter:
            win.start()
            x = batch["input_ids"].to(device)
            y = batch["labels"].to(device)

            # 每个 step 手动设置 lr（不用 scheduler.step()）:
            # 断点续训时 step 从 start_step 继续，手动乘 mult 更直观。
            if args.lr_scheduler == "wsd":
                lr_mult = get_lr_wsd(
                    step,
                    total_steps,
                    args.warmup_ratio,
                    args.stable_ratio,
                    args.min_lr_ratio,
                    args.wsd_decay_style,
                )
            else:
                lr_mult = get_lr_cosine(step, total_steps, args.warmup_ratio, args.min_lr_ratio)
            lr = args.lr * lr_mult
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            # 梯度累积 + no_sync: no_sync 内跳过每个 micro-batch 的
            # all-reduce，最后一步才同步一次 → 通信量 ÷ accumulate；
            # epoch 末尾不足 accumulate 的残差批也强制触发 step，避免梯度悬置。
            denom, is_last_acc = accumulation_window(
                batch_idx - skip, len(loader) - skip, args.accumulate
            )
            sync_ctx = (
                model.no_sync() if (dist.is_initialized() and not is_last_acc) else nullcontext()
            )

            # 前向 + loss: safe_autocast BF16 自动混合精度 (GPU/CPU 自适应)
            with sync_ctx, safe_autocast(enabled=(device.type == "cuda")):
                logits, _, aux_loss, _ = model(x)
                # dataset 已做好 shift（y[i]=x[i+1]，无 pad 无需 ignore_index）。
                # 文档边界掩码（对齐 SmolLM `_use_doc_masking` / 工业轨 eod_mask_loss）:
                # x 为 EOD(=2, im_end) 的位置其目标是下一文档首 token，跨文档预测不参与 loss，
                # 只训练"生成 EOD 本身"；label_smoothing=0.1: 压 one-hot 过自信 (LLaMA 标配)。
                eod_id = tokenizer.eos_id  # 预训练文档边界 = <|im_end|> (2)
                doc_mask = (x != eod_id).float()
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    y.view(-1),
                    reduction="none",
                    label_smoothing=args.label_smoothing,
                )
                loss = (loss.view_as(x) * doc_mask).sum() / doc_mask.sum()
                # MoE aux loss: 驱动 router 均衡分配 token (0.01 是 Switch 标准值)
                loss = loss + 0.01 * aux_loss
                # z-loss: 正则化 logits 量级，防 softmax 饱和到 one-hot 梯度消失
                if args.z_loss > 0:
                    z = logits.float().logsumexp(dim=-1).pow(2).mean()
                    loss = loss + args.z_loss * z

            # AMP 协议: scale(loss).backward → unscale → clip → step → update；
            # clip 必须 unscale 后 (阈值作用于 ×scale 梯度会失准)；
            # 梯度 inf/nan 时 scaler 跳过 step 并减半 scale。
            scaler.scale(loss / denom).backward()
            win.add_loss(loss.item())
            local_samples = x.size(0)
            epoch_consumed += local_samples * world_size
            consumed_train_samples += local_samples * world_size
            win.stop(local_samples * model_cfg.max_seq_len)

            if is_last_acc:
                scaler.unscale_(optimizer)
                # K4: 接住 clip 返回值（裁剪前总范数）→ 面板 grad_norm 曲线（窗口内 max）
                grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.clip))
                win.add_grad_norm(grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                step += 1

            # 观测输出仅在本 accumulate 组末发生一次（重复守卫同 save/val）。
            # --pbar(默认): 每组末 update + set_postfix，loss/lr/tok/s 每步连续刷新
            # （对齐旧 base_trainer 节奏：从第 1 步就有值、平滑不跳跃）；
            # GPU 显存走缓存（查询较重——NVML 缺失时起 nvidia-smi 子进程，
            # 每步执行太贵——每 log_interval 步刷新一次，显存变化缓慢无感）。
            # --no-pbar 日志式: 每 log_interval 步打一行；wandb 两模式同节奏。
            if is_main_process() and is_last_acc:
                if args.pbar:
                    pbar.update(1)
                if step % args.log_interval == 0:
                    win.refresh_gpu()
                    progress_pct = 100.0 * step / max(1, total_steps)
                    window_loss = win.loss  # 窗口里至少有一个微批（is_last_acc 保证）
                    if not args.pbar:
                        print(
                            f"step {step}/{total_steps} ({progress_pct:.1f}%)  loss={window_loss:.4f}  lr={lr:.6f}  {win.tok_per_s / 1e3:.1f}k tok/s  GPU:{win.gpu_mem:.1f}/{win.gpu_mem_total:.1f}G"
                        )
                    # 哨兵指标行（契约见 gleamlm/utils/metrics.py）: 面板解析侧优先
                    # 消费结构化行, 人类可读行的格式变化不再静默断曲线;
                    # --pbar 分支同样按 log_interval 发射（tqdm 帧只作回退）。
                    # loss 记窗口均值（自上次记录至今的全部微批平均）
                    emit_metric(
                        split="train",
                        step=step,
                        total=total_steps,
                        lr=lr,
                        **win.emit_kwargs(),
                    )
                    if wandb is not None:
                        wandb.log(
                            {
                                "loss": window_loss,
                                "lr": optimizer.param_groups[0]["lr"],
                                "step": step,
                                "epoch": epoch,
                                "progress_pct": progress_pct,
                                "tok_per_sec": win.tok_per_s,
                                "time_per_step_ms": win.last_dt * 1000,
                                "gpu_util": win.gpu_util,
                                "gpu_mem_gb": win.gpu_mem,
                                "gpu_mem_peak_gb": win.gpu_mem_peak,
                            },
                            step=step,
                        )
                    # TensorBoard 与 wandb 同节奏同指标（--tensorboard 时启用，
                    # 与 wandb 相互独立：未装/未开 wandb 也能本地看训练曲线）
                    if writer is not None:
                        writer.add_scalar("Train/Loss", window_loss, step)
                        writer.add_scalar("Train/LR", optimizer.param_groups[0]["lr"], step)
                        writer.add_scalar("Train/TokPerSec", win.tok_per_s, step)
                    win.reset()
                if args.pbar:
                    # 每步刷新（旧 base_trainer 组末 set_postfix 同款），
                    # 数值连续变化；重绘频率由 mininterval=5 节流
                    pbar.set_postfix(
                        {
                            "loss": f"{loss.item():.4f}",
                            "lr": f"{lr:.6f}",
                            "tok/s": f"{win.tok_per_s / 1e3:.1f}k",
                            "GPU": f"{win.gpu_mem:.1f}/{win.gpu_mem_total:.1f}G",
                        }
                    )

            # 周期保存/验证与日志同规则：只在组末判定一次，否则命中步会
            # 被组内每个 micro-batch 重复执行（save 重复全量写盘、val 重复跑整集）。
            if is_main_process() and is_last_acc and step > 0 and step % args.save_interval == 0:
                ckpt_path = os.path.join(args.output_dir, f"step_{step}.pt")
                torch.save(
                    {
                        "step": step,
                        "epoch": epoch,
                        "batch": batch_idx + 1,
                        "acc": 0,
                        "epoch_consumed_samples": epoch_consumed,
                        "epoch_size": epoch_size,
                        "consumed_train_samples": consumed_train_samples,
                        "_config": _ckpt_model_config(model_cfg, tokenizer.get_vocab_size()),
                        "model_state_dict": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                        "loss": loss.item(),
                    },
                    ckpt_path,
                )
                print(f"Saved: {ckpt_path}")

            # 周期验证 + best model
            if (
                is_main_process()
                and is_last_acc
                and val_loader is not None
                and step > 0
                and step % val_interval == 0
            ):
                raw_model.eval()
                # 仅 rank 0 跑完整 val 集 (val_loader 只在 rank 0 构建)；
                # world_size=1 跳过 all_reduce，避免其他 rank 不参与验证导致的死锁。
                val_loss, val_ppl = evaluate(
                    raw_model,
                    val_loader,
                    device,
                    pad_token_id=tokenizer.pad_id,
                    world_size=1,
                    # YAML max_val_batches 采样上限 (null=全量); nano 200 = 快测一小段
                    max_batches=args.max_val_batches,
                )
                raw_model.train()
                print(f"  Val step {step}: loss={val_loss:.4f}  ppl={val_ppl:.2f}")
                emit_metric(split="val", step=step, loss=val_loss, ppl=val_ppl)
                if writer is not None:
                    writer.add_scalar("Eval/Loss", val_loss, step)
                    writer.add_scalar("Eval/Perplexity", val_ppl, step)
                if wandb is not None:
                    wandb.log({"val_loss": val_loss, "val_ppl": val_ppl, "step": step}, step=step)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_path = os.path.join(args.output_dir, "best_model.pt")
                    torch.save(
                        {
                            "step": step,
                            "epoch": epoch,
                            "_config": _ckpt_model_config(model_cfg, tokenizer.get_vocab_size()),
                            "model_state_dict": raw_model.state_dict(),
                            "val_loss": val_loss,
                            "val_ppl": val_ppl,
                        },
                        best_path,
                    )
                    print(f"  Best model saved (val_loss={val_loss:.4f}) -> {best_path}")

        epoch_duration = time.perf_counter() - epoch_start
        if is_main_process():
            print(f"Epoch {epoch} done: {epoch_duration:.0f}s = {epoch_duration / 60:.1f} min")
            if wandb is not None:
                wandb.log({"epoch": epoch, "epoch_duration": epoch_duration}, step=step)

    if pbar is not None:
        pbar.close()

    if is_main_process():
        ckpt_path = os.path.join(args.output_dir, "final.pt")
        torch.save(
            {
                "step": step,
                "epoch": args.epochs,
                "_config": _ckpt_model_config(model_cfg, tokenizer.get_vocab_size()),
                "model_state_dict": raw_model.state_dict(),
            },
            ckpt_path,
        )
        print(f"Done. Final checkpoint: {ckpt_path}")
        if writer is not None:
            writer.close()
        if wandb is not None:
            wandb.finish()


def _ckpt_model_config(model_cfg: ModelConfig, vocab_size: int) -> dict:
    """记录模型真实结构，供下游 (grpo/ppo/distill/serve) 精确重建。"""
    result = model_cfg.model_dump()
    result["vocab_size"] = vocab_size
    return result


def _load_training_defaults(training_path: str | None) -> dict[str, Any]:
    """从训练 YAML 加载超参默认值，CLI 可覆盖。"""
    if training_path is None:
        return {}
    cfg = load_config(training_path, scope="training")
    t = cfg.training
    lr = cfg.lr
    return {
        "epochs": t.epochs,
        "batch_size": t.batch_size,
        "accumulate": t.accumulate_grad,
        "weight_decay": t.weight_decay,
        "clip": t.clip_grad,
        "log_interval": t.log_interval,
        "save_interval": t.save_interval,
        "eval_interval": t.eval_interval,
        "max_val_batches": t.max_val_batches,
        "seed": t.seed,
        "lr_scheduler": lr.type,
        "wsd_decay_style": lr.wsd_decay_style,
        "lr": lr.lr,
        "warmup_ratio": lr.warmup_ratio,
        "stable_ratio": lr.stable_ratio,
        "min_lr_ratio": lr.min_lr_ratio,
        "z_loss": cfg.advanced.z_loss_weight,
        "label_smoothing": t.label_smoothing,
        "num_workers": cfg.advanced.num_workers or 0,
        "tokenizer_path": cfg.data.tokenizer_path or "",
        "data_dir": cfg.data.data_dir or "",
        "checkpoint_dir": cfg.data.checkpoint_dir or "",
        "val_data": cfg.data.val_data or "",
    }


def _show_full_help():
    """不带 --model 时也能显示完整帮助。"""
    p = argparse.ArgumentParser(
        description="GleamLM pretraining (DDP-ready)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  python pretrain.py --model manual/configs/nano.yaml --data ./data.txt
  python pretrain.py --model manual/configs/nano.yaml --data ./data.txt --lr 5e-4
  torchrun --nproc_per_node=4 pretrain.py --model manual/configs/lite.yaml --data ./data.txt""",
    )
    p.add_argument(
        "--model",
        type=str,
        required=True,
        help="模型架构 YAML (manual/configs/*.yaml，完整 GleamLMConfig 结构时自动取 model 段) — 必传",
    )
    p.add_argument(
        "--training", type=str, default=None, help="训练默认超参 YAML (默认复用 --model 的同一文件)"
    )
    p.add_argument(
        "--data", type=str, default=None, help="预训练数据文件/目录 (未传回落 YAML data.data_dir)"
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="模型保存目录 (未传回落 YAML data.checkpoint_dir)",
    )
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--accumulate", type=int, default=8)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--tokenizer_path", type=str, default="")
    p.add_argument("--wandb_project", type=str, default=None)
    p.add_argument("--wandb_run_name", type=str, default=None)
    p.add_argument(
        "--pbar",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="用 tqdm 进度条输出（默认开；--no-pbar 切日志式；仅主进程渲染）",
    )
    p.print_help()


# 有 LOCAL_RANK → torchrun 启动走 DDP 初始化；没有 → 单卡直接训练。
# 一个脚本两种用法，无需用户判断。


def main():
    # 1. --help 不带 --model 时直接显示
    if "--help" in sys.argv or "-h" in sys.argv:
        _show_full_help()
        return

    # 2. 预解析 model/training
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--model", type=str, required=True)
    pre_parser.add_argument("--training", type=str, default=None)
    pre_args, remaining = pre_parser.parse_known_args()

    # 3. 加载模型架构（必须）
    model_cfg = ModelConfig.from_yaml(pre_args.model)

    # 3. 加载训练默认值 + 全量 parser
    # 未单独指定 --training 时复用 --model 的同一 YAML（其 training/lr/advanced 段
    # 即为训练默认值；纯模型架构文件则全部回落 argparse 内置默认）
    training_defaults = _load_training_defaults(pre_args.training or pre_args.model)
    parser = argparse.ArgumentParser(description="GleamLM pretraining (DDP-ready)")
    parser.add_argument(
        "--model",
        type=str,
        default=pre_args.model,
        help="模型架构 YAML (manual/configs/*.yaml，自动取 model 段)",
    )
    parser.add_argument(
        "--training",
        type=str,
        default=pre_args.training,
        help="训练默认超参 YAML (默认复用 --model 的同一文件)",
    )
    # 实验级超参 (CLI 可覆写): default 取 YAML (training_defaults 必读校验后恒有值;
    # 兜底数字仅为无 YAML 时的类型占位, 对齐 base.yaml 与 Pydantic 默认)
    parser.add_argument(
        "--data", type=str, default=None, help="预训练数据文件/目录 (未传回落 YAML data.data_dir)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="模型保存目录 (未传回落 YAML data.checkpoint_dir)",
    )
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=training_defaults.get("epochs", 1))
    parser.add_argument("--batch_size", type=int, default=training_defaults.get("batch_size", 8))
    parser.add_argument("--accumulate", type=int, default=training_defaults.get("accumulate", 8))
    parser.add_argument("--lr", type=float, default=training_defaults.get("lr", 4e-4))
    parser.add_argument(
        "--seed",
        type=int,
        default=training_defaults.get("seed", 42),
        help="随机种子（数据采样/参数初始化的确定性复现基准）",
    )
    # 执行选项
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--tokenizer_path", type=str, default="")
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument(
        "--val_data",
        type=str,
        default=None,
        help="验证数据 .bin/.idx 前缀（未传回落 YAML data.val_data; 空则不验证）",
    )
    parser.add_argument("--tensorboard", action="store_true", help="启用 TensorBoard 日志")
    parser.add_argument(
        "--pbar",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="用 tqdm 进度条输出（默认开；--no-pbar 切日志式；仅主进程渲染）",
    )
    args = parser.parse_args(remaining)
    args.model = None  # 清掉，不参与训练逻辑

    # ── 方案/基础设施级参数: 不暴露 CLI (YAML 单轨) ────────────────────
    # 原 --lr_scheduler/--warmup_ratio/.../--ddp_bucket_mb 等 15 个 CLI 口已撤,
    # 值统一在此从 training_defaults (YAML scope=training 必读校验) 注入 args,
    # train() 的 args.xxx 消费链不变; prefetch/ddp_bucket 从未进 YAML,
    # 属数据管道/DDP 基础设施, 维持代码常量。
    _resolved = {
        "lr_scheduler": training_defaults.get("lr_scheduler", "wsd"),
        "warmup_ratio": training_defaults.get("warmup_ratio", 0.02),
        "stable_ratio": training_defaults.get("stable_ratio", 0.80),
        "min_lr_ratio": training_defaults.get("min_lr_ratio", 0.1),
        "wsd_decay_style": training_defaults.get("wsd_decay_style", "linear"),
        "z_loss": training_defaults.get("z_loss", 1e-4),
        "weight_decay": training_defaults.get("weight_decay", 0.01),
        "clip": training_defaults.get("clip", 1.0),
        "label_smoothing": training_defaults.get("label_smoothing", 0.1),
        "log_interval": training_defaults.get("log_interval", 50),
        "save_interval": training_defaults.get("save_interval", 2000),
        "eval_interval": training_defaults.get("eval_interval", 500),
        "max_val_batches": training_defaults.get("max_val_batches"),
        "num_workers": training_defaults.get("num_workers", 0),
        "prefetch_factor": 2,
        "ddp_bucket_mb": 25,
    }
    for _key, _val in _resolved.items():
        setattr(args, _key, _val)

    # YAML data 路径覆盖（CLI 没传时才从 YAML 取）
    if training_defaults.get("tokenizer_path") and args.tokenizer_path == "":
        args.tokenizer_path = training_defaults["tokenizer_path"]
    if args.data is None:
        args.data = training_defaults.get("data_dir") or ""
    if not args.data:
        parser.error("缺少预训练数据: 传 --data 或在 YAML 配置 data.data_dir")
    if args.output_dir is None:
        args.output_dir = training_defaults.get("checkpoint_dir") or "./checkpoints"
    if args.val_data is None:
        # 与 --data 同模式: CLI 未传时回落 YAML data.val_data（空 = 不启用验证）
        args.val_data = training_defaults.get("val_data") or None

    # 4. 启动训练
    # 固定 seed（含模型初始化 + 确定性数据采样），保证实验可复现；
    # 与断点续训的确定性恢复配合：同一 seed 下重建的采样序列可精确回到断点。
    set_seed(args.seed)
    if is_main_process():
        print(f"Model: {pre_args.model}")
        print(
            f"  d_model={model_cfg.d_model}  layers={model_cfg.num_layers}  "
            f"heads={model_cfg.num_heads}/{model_cfg.num_kv_heads}  "
            f"d_ff={model_cfg.d_ff}  seq_len={model_cfg.max_seq_len}"
        )
    if "LOCAL_RANK" in os.environ:
        ddp_setup()
    try:
        train(args, model_cfg)
    except KeyboardInterrupt:
        # Ctrl+C 优雅退出：pbar 随栈展开 GC 自动 close（tqdm __del__），
        # 此处只做提示；step_*.pt 每 save_interval 步已落盘，可断点续训。
        if is_main_process():
            print("\n训练被中断 (Ctrl+C)。")
            print(
                f"续训: python manual/pretrain.py --model {pre_args.model} "
                f"--data {args.data} --resume {args.output_dir}/step_*.pt"
            )
        raise SystemExit(130) from None
    finally:
        if dist.is_initialized():
            ddp_cleanup()


if __name__ == "__main__":
    from gleamlm.utils.logging_utils import setup_cli_logging

    setup_cli_logging()
    main()
