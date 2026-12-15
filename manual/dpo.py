"""GleamLM 统一 DPO 偏好对齐脚本。通过 --variant 选择配置。

用法:
    python manual/dpo.py --variant nano
    python manual/dpo.py --variant lite --model_path checkpoints/lite/sft/sft_best.pt
"""

import argparse
import math
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from gleamlm.data.dpo_data import DPODataset, dpad_collate
from gleamlm.models.model import GleamLMModel
from gleamlm.tokenizer.tokenizer import BBPETokenizer
from gleamlm.trainer.base_trainer import (
    accumulation_window,
    create_scaler,
    evaluate_generations,
    optimizer_step,
    set_seed,
)
from gleamlm.trainer.dpo_loss import (
    compute_log_probs,
    dpo_loss,
    evaluate_dpo_loss,
    get_reference_logps,
)
from gleamlm.trainer.schedulers import get_lr_cosine, get_lr_wsd
from gleamlm.utils.config import (
    DEFAULT_TOKENIZER_PATH,
    extract_checkpoint_config,
    load_config,
)
from gleamlm.utils.meter import MetricWindow
from gleamlm.utils.metrics import emit_metric
from gleamlm.utils.torch_utils import clean_state_dict, safe_autocast

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SCRIPT_DIR)


def main() -> None:
    parser = argparse.ArgumentParser(description="GleamLM DPO 偏好对齐")
    parser.add_argument(
        "--variant",
        type=str,
        required=True,
        help="配置模板名 (读 {config_dir}/{variant}.yaml)",
    )
    parser.add_argument(
        "--config_dir",
        type=str,
        default=os.path.join(_ROOT_DIR, "manual", "configs"),
        help="YAML 配置目录 (手写轨专用)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="覆写训练轮数")
    parser.add_argument("--lr", type=float, default=None, help="覆写学习率")
    parser.add_argument("--beta", type=float, default=None, help="覆写 DPO beta")
    parser.add_argument("--batch_size", type=int, default=None, help="覆写 batch size")
    parser.add_argument("--accumulate_grad", type=int, default=None, help="覆写梯度累积步数")
    parser.add_argument("--max_seq_len", type=int, default=None, help="覆写序列长度")
    parser.add_argument("--data_path", type=str, default=None, help="覆写 DPO 数据路径")
    parser.add_argument(
        "--val_data",
        type=str,
        default=None,
        help="验证数据路径 (JSONL; 未传回落 YAML dpo.val_data; 空则不评估)",
    )
    parser.add_argument(
        "--eval_interval",
        type=int,
        default=None,
        help="val 评估间隔 (optimizer step; 未传回落 YAML dpo.eval_interval; 空 = 每 epoch 末一次)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="SFT 模型路径 (默认: checkpoints/{variant}/sft/sft_best.pt)",
    )
    parser.add_argument(
        "--tokenizer_path", type=str, default=DEFAULT_TOKENIZER_PATH, help="BBPE 分词器目录"
    )
    parser.add_argument("--output_dir", type=str, default=None, help="DPO 模型保存目录")
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        choices=["cosine", "wsd"],
        default=None,
        help="覆写学习率调度器 (默认取 manual/configs/{variant}.yaml dpo.lr_scheduler)",
    )
    parser.add_argument(
        "--stable_ratio",
        type=float,
        default=None,
        help="覆写 WSD stable 阶段占比 (默认取 YAML dpo.stable_ratio)",
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=None,
        help="覆写 warmup 比例 (默认取 YAML dpo.warmup_ratio)",
    )
    parser.add_argument("--min_lr_ratio", type=float, default=None, help="覆写最小学习率比例")
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=None,
        help="覆写权重衰减 (默认随 SFT checkpoint 顶层, 旧产物回落 _config/YAML)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="随机种子 (对齐 pretrain.py 的 --seed)"
    )

    cli_args = parser.parse_args()

    config_path = os.path.join(cli_args.config_dir, f"{cli_args.variant}.yaml")
    if not os.path.isfile(config_path):
        raise SystemExit(
            f"配置不存在: {config_path} (--variant 指定配置模板名, --config_dir 指定目录)"
        )
    # 单轨 Pydantic 配置: 字段校验/默认值唯一来源 (gleamlm/utils/config.py)
    cfg = load_config(config_path, _ROOT_DIR, scope="dpo")

    model_path = cli_args.model_path or os.path.join(cfg.data.checkpoint_dir, "sft", "sft_best.pt")
    data_path = cli_args.data_path or cfg.dpo.data_path
    # K8 val 裁决链（与 pretrain.py 同模式）: CLI 未传 → 回落 YAML dpo.val_data（空 = 不评估）
    val_data = cli_args.val_data if cli_args.val_data is not None else (cfg.dpo.val_data or None)
    eval_interval = (
        cli_args.eval_interval if cli_args.eval_interval is not None else cfg.dpo.eval_interval
    )
    output_dir = cli_args.output_dir or os.path.join(cfg.data.checkpoint_dir, "dpo")

    lr = cli_args.lr if cli_args.lr is not None else cfg.dpo.lr
    beta = cli_args.beta if cli_args.beta is not None else cfg.dpo.beta
    epochs = cli_args.epochs if cli_args.epochs is not None else cfg.dpo.epochs
    batch_size = cli_args.batch_size if cli_args.batch_size is not None else cfg.dpo.batch_size
    accumulate_grad = (
        cli_args.accumulate_grad
        if cli_args.accumulate_grad is not None
        else cfg.dpo.accumulate_grad
    )
    max_seq_len = cli_args.max_seq_len if cli_args.max_seq_len is not None else cfg.dpo.max_seq_len
    warmup_ratio = (
        cli_args.warmup_ratio if cli_args.warmup_ratio is not None else cfg.dpo.warmup_ratio
    )
    min_lr_ratio = (
        cli_args.min_lr_ratio if cli_args.min_lr_ratio is not None else cfg.dpo.min_lr_ratio
    )
    # CLI 覆写 > checkpoint 顶层 > _config > 当前 variant YAML; weight_decay 是
    # 训练超参, 自 SFT 保存起放 checkpoint 顶层 (commit 32601f1 曾误入 _config,
    # 旧产物仍可能带, 故保 _config 一级回落); 老 checkpoint 缺键则回落 YAML
    weight_decay = cli_args.weight_decay
    clip_grad = cfg.training.clip_grad
    lr_scheduler = (
        cli_args.lr_scheduler if cli_args.lr_scheduler is not None else cfg.dpo.lr_scheduler
    )
    stable_ratio = (
        cli_args.stable_ratio if cli_args.stable_ratio is not None else cfg.dpo.stable_ratio
    )

    set_seed(cli_args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variant_name = cli_args.variant.upper()
    print("=" * 60)
    print(f"GleamLM-{variant_name} DPO 偏好对齐")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Data: {data_path}")
    print(f"Model: {model_path}")
    print(f"LR: {lr:.1e}, Beta: {beta}, Epochs: {epochs}, Batch: {batch_size}")

    tokenizer = BBPETokenizer.load(cli_args.tokenizer_path)
    print(f"Tokenizer vocab: {tokenizer.get_vocab_size()}")

    sft_ckpt = torch.load(model_path, map_location=device, weights_only=False)

    # 结构快照统一从 _config 读（纯 dict；旧 args 格式已不再兼容）
    sft_cfg = extract_checkpoint_config(sft_ckpt)
    model_kwargs = {
        "vocab_size": sft_cfg["vocab_size"],
        "d_model": sft_cfg["d_model"],
        "num_layers": sft_cfg["num_layers"],
        "num_heads": sft_cfg["num_heads"],
        "num_kv_heads": sft_cfg["num_kv_heads"],
        "d_ff": sft_cfg["d_ff"],
        "dropout": sft_cfg.get("dropout", cfg.model.dropout),
        "max_seq_len": sft_cfg.get("max_seq_len", max_seq_len),
        "pad_token_id": sft_cfg.get("pad_token_id", 0),
    }

    # 结构字段一律以 SFT checkpoint _config 为准（与上方 model_kwargs 一致），
    # 缺键才回落到当前 variant YAML，避免 variant 与 checkpoint 不一致时静默用错开关。
    flash_attn = sft_cfg.get("use_flash_attn", cfg.model.use_flash_attn)
    if weight_decay is None:
        weight_decay = sft_ckpt.get(
            "weight_decay", sft_cfg.get("weight_decay", cfg.training.weight_decay)
        )

    policy_model = GleamLMModel(
        **model_kwargs,
        use_flash_attn=flash_attn,
    ).to(device)
    sft_state = clean_state_dict(
        sft_ckpt["model_state_dict" if "model_state_dict" in sft_ckpt else "model"]
    )
    policy_model.load_state_dict(sft_state)
    print(f"Policy model: {policy_model.get_num_params()[0] / 1e6:.2f}M params")

    ref_model = GleamLMModel(
        **model_kwargs,
        use_flash_attn=flash_attn,
    ).to(device)
    ref_model.load_state_dict(sft_state)
    for p in ref_model.parameters():
        p.requires_grad = False
    # 参考模型恒 eval（get_reference_logps 内每次调用也会重申; 此处显式声明意图）——
    # 训练循环只切 policy 的 mode, 若 ref 残留 train 且开 dropout, reference logps 会随机
    ref_model.eval()
    print("Reference model: frozen")

    dataset = DPODataset(data_path, tokenizer, max_seq_len=max_seq_len)
    print(f"DPO pairs: {len(dataset)}")

    effective_batch = batch_size * accumulate_grad
    print(f"Batch: {batch_size} x {accumulate_grad} = {effective_batch}")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=dpad_collate,
        num_workers=0,
        pin_memory=True,
    )

    # K8: held-out val（与 train 同 dpo_loss 口径；collate 复用）→ 面板 val 曲线
    val_loader = None
    if val_data:
        val_dataset = DPODataset(val_data, tokenizer, max_seq_len=max_seq_len)
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=dpad_collate,
            num_workers=0,
            pin_memory=True,
        )
        print(f"Val pairs: {len(val_dataset)}")

    optimizer = torch.optim.AdamW(
        policy_model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=weight_decay,
    )

    total_steps = math.ceil(len(dataloader) / accumulate_grad) * epochs
    scaler = create_scaler()

    print("\n--- DPO 前生成基线 ---")
    eval_prompts = [
        "你好，请介绍一下你自己。",
        "什么是机器学习？",
        "请用一句话描述北京的秋天。",
        "写一首关于春天的五言诗。",
        "请解释一下什么是光合作用。",
    ]
    evaluate_generations(policy_model, tokenizer, eval_prompts, "DPO 生成评估")
    policy_model.train()

    # 模型结构快照: 供下游 (opd/serve) 经 extract_checkpoint_config 精确重建。
    # 字段与 GleamLMModel 构建参数一一对应，纯 dict（weights_only 安全）。
    _ckpt_cfg = {
        "vocab_size": model_kwargs["vocab_size"],
        "d_model": model_kwargs["d_model"],
        "num_layers": model_kwargs["num_layers"],
        "num_heads": model_kwargs["num_heads"],
        "num_kv_heads": model_kwargs["num_kv_heads"],
        "d_ff": model_kwargs["d_ff"],
        "dropout": model_kwargs["dropout"],
        "max_seq_len": model_kwargs["max_seq_len"],
        "pad_token_id": model_kwargs["pad_token_id"],
        "use_flash_attn": flash_attn,
    }

    global_step = 0
    log_interval = 50
    # 监控累积器（吞吐 / 显存 / 窗口 loss 均值 / 窗口 grad_norm max）——
    # 口径与实现见 gleamlm/utils/meter.py，7 个训练脚本共用同一份。
    win = MetricWindow(device)
    # DPO 专属的窗口监控量（margin/acc）：MetricWindow 不认识任务语义，故留在本脚本。
    # 分母是 log_pairs（配对总数）而非批数 —— 与 loss 的分母刻意不同。
    log_term_sum = 0.0
    log_term_pos = 0
    log_pairs = 0

    for epoch in range(epochs):
        policy_model.train()
        epoch_loss = 0.0
        n_batches = 0

        pbar = tqdm(dataloader, desc=f"DPO Epoch {epoch}", mininterval=3)

        for batch_idx, batch in enumerate(pbar):
            win.start()
            chosen_ids = batch["chosen_ids"].to(device)
            rejected_ids = batch["rejected_ids"].to(device)
            chosen_mask = batch["chosen_mask"].to(device)
            rejected_mask = batch["rejected_mask"].to(device)

            ref_cho, ref_rej = get_reference_logps(
                ref_model, chosen_ids, rejected_ids, chosen_mask, rejected_mask
            )

            with safe_autocast():
                c_logits, _, _, _ = policy_model(chosen_ids)
                r_logits, _, _, _ = policy_model(rejected_ids)
                policy_cho = compute_log_probs(c_logits.float(), chosen_ids, chosen_mask)
                policy_rej = compute_log_probs(r_logits.float(), rejected_ids, rejected_mask)
                loss = dpo_loss(policy_cho, policy_rej, ref_cho, ref_rej, beta)

            denom, is_accum_step = accumulation_window(batch_idx, len(dataloader), accumulate_grad)
            loss = loss / denom
            scaler.scale(loss).backward()
            # 本微批 token = 2 × batch × seq —— 一个微批含 chosen / rejected 两次前向
            win.stop(2 * batch_size * max_seq_len)
            if is_accum_step:
                if lr_scheduler == "wsd":
                    lr_mult = get_lr_wsd(
                        global_step, total_steps, warmup_ratio, stable_ratio, min_lr_ratio
                    )
                else:
                    lr_mult = get_lr_cosine(global_step, total_steps, warmup_ratio, min_lr_ratio)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * lr_mult
                step_grad_norm = optimizer_step(
                    optimizer, scaler, parameters=policy_model.parameters(), clip_grad=clip_grad
                )
                win.add_grad_norm(step_grad_norm)
                global_step += 1
                # K8: per-step 模式 val 评估（eval_interval 为正数时）；epoch 末模式见循环外
                if (
                    val_loader is not None
                    and eval_interval
                    and eval_interval > 0
                    and global_step % eval_interval == 0
                ):
                    policy_model.eval()
                    val_loss, val_margin, val_acc = evaluate_dpo_loss(
                        policy_model, ref_model, val_loader, beta, device
                    )
                    policy_model.train()
                    print(
                        f"  Val step {global_step}: loss={val_loss:.4f}  "
                        f"margin={val_margin:.4f}  acc={val_acc:.3f}"
                    )
                    emit_metric(
                        split="val",
                        step=global_step,
                        loss=val_loss,
                        margin=val_margin,
                        acc=val_acc,
                    )

            batch_loss = loss.item() * denom  # 还原 /denom 缩放, 微批原始 loss
            epoch_loss += batch_loss
            n_batches += 1
            win.add_loss(batch_loss)
            # DPO 专属监控量（设计文档 §7.3）。定义与 dpo_loss 自洽, 不另发明量:
            #   term   = (logπ_c - logπ_ref_c) - (logπ_r - logπ_ref_r)
            #   margin = β · mean(term)     ← loss = -logsigmoid(β·term) 的 pre-sigmoid 值,
            #                                  正 = 偏好 chosen, 与 loss 一一对应
            #   acc    = mean(term > 0)     ← chosen 隐式奖励高于 rejected 的配对占比
            # 逐批累计（no_grad, 不进入训练路径）, 记录时取窗口均值
            with torch.no_grad():
                _term = (policy_cho - ref_cho) - (policy_rej - ref_rej)
            log_term_sum += _term.sum().item()
            log_term_pos += int((_term > 0).sum().item())
            log_pairs += _term.numel()

            if batch_idx % log_interval == log_interval - 1:
                if lr_scheduler == "wsd":
                    lr_mult = get_lr_wsd(
                        global_step, total_steps, warmup_ratio, stable_ratio, min_lr_ratio
                    )
                else:
                    lr_mult = get_lr_cosine(global_step, total_steps, warmup_ratio, min_lr_ratio)
                cur_lr = lr * lr_mult
                window_loss = win.loss
                pbar.set_postfix({"loss": f"{window_loss:.4f}", "lr": f"{cur_lr:.2e}"})
                # margin/acc 与 loss 同口径取窗口均值。
                # **不放进 set_postfix**: tqdm 帧的 N/M 是 dataloader 位置而非 global_step,
                # 经正则回退路径入库会落在错的 x 上 —— 所以只走哨兵（step 由下面显式给出）。
                dpo_margin = beta * log_term_sum / max(log_pairs, 1)
                dpo_acc = log_term_pos / max(log_pairs, 1)
                # 哨兵指标行（契约见 gleamlm/utils/metrics.py）: 面板优先消费,
                # 不再依赖 tqdm 帧格式; step 用 global_step（跨 epoch 单调递增）。
                win.refresh_gpu()  # 显存按上报节奏采样（查询较重，不逐步查）
                emit_metric(
                    split="train",
                    step=global_step,
                    total=total_steps,
                    lr=cur_lr,
                    margin=dpo_margin,
                    acc=dpo_acc,
                    **win.emit_kwargs(),
                )
                win.reset()
                log_term_sum = 0.0
                log_term_pos = 0
                log_pairs = 0

        epoch_loss /= max(n_batches, 1)
        avg_loss = epoch_loss

        if win.batches:
            # 尾部残窗（本 epoch 末不足 log_interval 的批）补记一点后清零,
            # 避免记录窗口跨 epoch 混合
            cur_lr = optimizer.param_groups[0]["lr"]
            window_loss = win.loss
            pbar.set_postfix({"loss": f"{window_loss:.4f}", "lr": f"{cur_lr:.2e}"})
            win.refresh_gpu()
            emit_metric(
                split="train",
                step=global_step,
                total=total_steps,
                lr=cur_lr,
                margin=beta * log_term_sum / max(log_pairs, 1),
                acc=log_term_pos / max(log_pairs, 1),
                **win.emit_kwargs(),
            )
            win.reset()
            log_term_sum = 0.0
            log_term_pos = 0
            log_pairs = 0

        print(f"\n--- DPO Epoch {epoch} 生成评估 ---")
        evaluate_generations(policy_model, tokenizer, eval_prompts, "DPO 生成评估")
        policy_model.train()

        # K8: per-epoch 模式 val 评估（仅 eval_interval=None 时每 epoch 末一次）;
        # 正数走训练内 per-step 通道（此处跳过以免同 step 双点）, ≤0 关闭评估
        if val_loader is not None and eval_interval is None:
            policy_model.eval()
            val_loss, val_margin, val_acc = evaluate_dpo_loss(
                policy_model, ref_model, val_loader, beta, device
            )
            policy_model.train()
            print(
                f"  Val epoch {epoch}: loss={val_loss:.4f}  "
                f"margin={val_margin:.4f}  acc={val_acc:.3f}"
            )
            emit_metric(
                split="val",
                step=global_step,
                loss=val_loss,
                margin=val_margin,
                acc=val_acc,
            )

        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {epoch}: dpo_loss={avg_loss:.4f}, lr={cur_lr:.2e}")

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "dpo_best.pt")
    torch.save(
        {
            "model_state_dict": policy_model.state_dict(),
            "dpo_loss": avg_loss,
            "_config": _ckpt_cfg,
        },
        save_path,
    )
    print(f"Model saved: {save_path}")

    print("\n" + "=" * 60)
    print("DPO 训练完成，最终生成评估")
    print("=" * 60)
    evaluate_generations(policy_model, tokenizer, eval_prompts, "DPO 生成评估")

    print(f"\nFinal dpo_loss: {avg_loss:.4f}")
    print(f"Models saved to: {output_dir}")


if __name__ == "__main__":
    from gleamlm.utils.logging_utils import setup_cli_logging

    setup_cli_logging()
    main()
