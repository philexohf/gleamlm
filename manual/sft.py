"""GleamLM 统一 SFT 指令微调脚本。通过 --variant 选择配置。

用法:
    python manual/sft.py --variant nano
    python manual/sft.py --variant lite --model_path checkpoints/lite/final.pt
"""

import argparse
import math
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from gleamlm.data.sft_data import SFTDataset
from gleamlm.models.model import GleamLMModel
from gleamlm.tokenizer.tokenizer import BBPETokenizer
from gleamlm.trainer.base_trainer import (
    accumulation_window,
    create_scaler,
    evaluate_generations,
    evaluate_sft_loss,
    optimizer_step,
    set_seed,
)
from gleamlm.trainer.schedulers import get_lr_cosine, get_lr_wsd
from gleamlm.utils.config import DEFAULT_TOKENIZER_PATH, load_config
from gleamlm.utils.meter import MetricWindow
from gleamlm.utils.metrics import emit_metric
from gleamlm.utils.torch_utils import clean_state_dict, safe_autocast

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_SCRIPT_DIR)


def main():
    parser = argparse.ArgumentParser(description="GleamLM SFT 指令微调")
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
    parser.add_argument("--batch_size", type=int, default=None, help="覆写 batch size")
    parser.add_argument("--accumulate_grad", type=int, default=None, help="覆写梯度累积步数")
    parser.add_argument("--max_seq_len", type=int, default=None, help="覆写序列长度")
    parser.add_argument("--data_path", type=str, default=None, help="覆写 SFT 数据路径")
    parser.add_argument(
        "--val_data",
        type=str,
        default=None,
        help="验证数据路径 (JSONL; 未传回落 YAML sft.val_data; 空则不评估)",
    )
    parser.add_argument(
        "--eval_interval",
        type=int,
        default=None,
        help="val 评估间隔 (optimizer step; 未传回落 YAML sft.eval_interval; 空 = 每 epoch 末一次)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="预训练模型路径 (默认: checkpoints/{variant}/final.pt)",
    )
    parser.add_argument(
        "--tokenizer_path", type=str, default=DEFAULT_TOKENIZER_PATH, help="BBPE 分词器目录"
    )
    parser.add_argument("--save_dir", type=str, default=None, help="SFT 模型保存目录")
    parser.add_argument("--resume", type=str, default=None, help="从 checkpoint 续训")
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        choices=["cosine", "wsd"],
        default=None,
        help="覆写学习率调度器 (默认取 manual/configs/{variant}.yaml sft.lr_scheduler)",
    )
    parser.add_argument(
        "--stable_ratio",
        type=float,
        default=None,
        help="覆写 WSD stable 阶段占比 (默认取 YAML sft.stable_ratio)",
    )
    parser.add_argument(
        "--min_lr_ratio",
        type=float,
        default=None,
        help="覆写最小学习率比例 (默认取 YAML sft.min_lr_ratio)",
    )
    parser.add_argument(
        "--lr_decay_steps",
        type=int,
        default=None,
        help="LR 衰减视野步数 (默认取 YAML sft.lr_decay_steps; 未设 = 跟随实际总步数)。"
        "smoke 短跑时设为完整计划步数可保持 LR 曲线形状不塌",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=None,
        help="覆写权重衰减 (默认取 manual/configs/{variant}.yaml sft.weight_decay)",
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=None,
        help="覆写 warmup 比例 (默认取 YAML sft.warmup_ratio)",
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
    cfg = load_config(config_path, _ROOT_DIR, scope="sft")

    # 默认加载预训练最终产物 final.pt；老 checkpoint 树仅有 best_model.pt（验证期最优）时回退
    if cli_args.model_path:
        model_path = cli_args.model_path
    else:
        model_path = None
        for _name in ("final.pt", "best_model.pt"):
            _cand = os.path.join(cfg.data.checkpoint_dir, _name)
            if os.path.exists(_cand):
                model_path = _cand
                break
        if model_path is None:
            # 两个候选都不存在: 仍指向 final.pt, 让加载处报出明确 FileNotFoundError
            model_path = os.path.join(cfg.data.checkpoint_dir, "final.pt")
    data_path = cli_args.data_path or cfg.sft.data_path
    # K8 val 裁决链（与 pretrain.py 同模式）: CLI 未传 → 回落 YAML sft.val_data（空 = 不评估）
    val_data = cli_args.val_data if cli_args.val_data is not None else (cfg.sft.val_data or None)
    eval_interval = (
        cli_args.eval_interval if cli_args.eval_interval is not None else cfg.sft.eval_interval
    )
    save_dir = cli_args.save_dir or os.path.join(cfg.data.checkpoint_dir, "sft")

    lr = cli_args.lr if cli_args.lr is not None else cfg.sft.lr
    epochs = cli_args.epochs if cli_args.epochs is not None else cfg.sft.epochs
    batch_size = cli_args.batch_size if cli_args.batch_size is not None else cfg.sft.batch_size
    accumulate_grad = (
        cli_args.accumulate_grad
        if cli_args.accumulate_grad is not None
        else cfg.sft.accumulate_grad
    )
    max_seq_len = cli_args.max_seq_len if cli_args.max_seq_len is not None else cfg.sft.max_seq_len
    warmup_ratio = (
        cli_args.warmup_ratio if cli_args.warmup_ratio is not None else cfg.sft.warmup_ratio
    )
    weight_decay = (
        cli_args.weight_decay if cli_args.weight_decay is not None else cfg.sft.weight_decay
    )
    inject_system_ratio = cfg.sft.inject_system_ratio
    clip_grad = cfg.training.clip_grad
    lr_scheduler = (
        cli_args.lr_scheduler if cli_args.lr_scheduler is not None else cfg.sft.lr_scheduler
    )
    stable_ratio = (
        cli_args.stable_ratio if cli_args.stable_ratio is not None else cfg.sft.stable_ratio
    )
    min_lr_ratio = (
        cli_args.min_lr_ratio if cli_args.min_lr_ratio is not None else cfg.sft.min_lr_ratio
    )
    lr_decay_steps = (
        cli_args.lr_decay_steps if cli_args.lr_decay_steps is not None else cfg.sft.lr_decay_steps
    )

    set_seed(cli_args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variant_name = cli_args.variant.upper()
    print("=" * 60)
    print(f"GleamLM-{variant_name} SFT 指令微调")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Data: {data_path}")
    if val_data:
        print(f"Val: {val_data}")
    print(f"Model: {model_path}")
    print(f"LR: {lr:.1e}, Epochs: {epochs}, Batch: {batch_size}, Seq: {max_seq_len}")

    tokenizer = BBPETokenizer.load(cli_args.tokenizer_path)
    print(f"Tokenizer vocab size: {tokenizer.get_vocab_size()}")

    model = GleamLMModel(
        vocab_size=tokenizer.get_vocab_size(),
        d_model=cfg.model.d_model,
        num_layers=cfg.model.num_layers,
        num_heads=cfg.model.num_heads,
        num_kv_heads=cfg.model.num_kv_heads,
        d_ff=cfg.model.d_ff,
        dropout=cfg.model.dropout,
        max_seq_len=max_seq_len,
        pad_token_id=tokenizer.pad_id,
        tie_weights=cfg.model.tie_weights,
        use_flash_attn=cfg.model.use_flash_attn,
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(clean_state_dict(checkpoint["model_state_dict"]), strict=True)
    print(f"Loaded pretrained model: {model_path}")
    total, trainable = model.get_num_params()
    print(f"Model params: {total / 1e6:.2f}M total, {trainable / 1e6:.2f}M trainable")

    train_dataset = SFTDataset(
        data_path=data_path,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        inject_system_ratio=inject_system_ratio,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=train_dataset.collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    # K8: held-out val（与 train 同 mask CE 口径）→ 面板 val 曲线；空则不评估
    val_loader = None
    if val_data:
        val_dataset = SFTDataset(
            data_path=val_data,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            inject_system_ratio=inject_system_ratio,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=val_dataset.collate_fn,
            num_workers=0,
            pin_memory=True,
        )
        print(f"Val dataset: {len(val_dataset)} samples, {len(val_loader)} batches")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=weight_decay,
    )

    total_steps = math.ceil(len(train_loader) / accumulate_grad) * epochs
    # LR 衰减视野与实际训练步数解耦 (lr_decay_steps 独立于 total_steps):
    # None 时与 total_steps 一致 (行为不变); 设值时 lr 调度按该视野算,
    # 面板进度/指标 total 仍用实际 total_steps
    decay_steps = lr_decay_steps if lr_decay_steps is not None else total_steps
    if decay_steps != total_steps:
        print(f"Steps: {total_steps} (lr_decay_steps: {decay_steps}) — lr 调度按 decay 视野走")
    scaler = create_scaler()

    start_epoch = 0
    best_loss = float("inf")

    if cli_args.resume:
        print(f"\nResuming from: {cli_args.resume}")
        resume_ckpt = torch.load(cli_args.resume, map_location=device, weights_only=False)
        model.load_state_dict(resume_ckpt["model_state_dict"])
        optimizer.load_state_dict(resume_ckpt["optimizer"])
        scaler.load_state_dict(resume_ckpt["scaler"])
        start_epoch = resume_ckpt["epoch"] + 1
        global_step = resume_ckpt.get("global_step", 0)
        best_loss = resume_ckpt.get("train_loss", float("inf"))
        print(
            f"  Resumed at epoch {start_epoch}, global_step={global_step}, "
            f"best_loss={best_loss:.4f}"
        )

    eval_prompts = [
        "你好，请介绍一下你自己。",
        "什么是机器学习？",
        "请用一句话描述北京的秋天。",
        "写一首关于春天的五言诗。",
        "请解释一下什么是光合作用。",
    ]

    print("\n--- SFT 前生成基线 ---")
    model.eval()
    evaluate_generations(model, tokenizer, eval_prompts, "SFT 生成评估")
    model.train()

    os.makedirs(save_dir, exist_ok=True)
    if not cli_args.resume:
        global_step = 0

    # 模型结构快照: 供下游 (dpo/opd/ppo/grpo/serve) 经 extract_checkpoint_config 精确重建。
    # 字段与 GleamLMModel 构建参数一一对应，纯 dict（weights_only 安全）。
    # weight_decay 为训练超参，放 checkpoint 顶层（不混入 _config，否则下游
    # load_model_for_inference 全键透传构造模型会崩）。
    _ckpt_cfg = {
        "vocab_size": tokenizer.get_vocab_size(),
        "d_model": cfg.model.d_model,
        "num_layers": cfg.model.num_layers,
        "num_heads": cfg.model.num_heads,
        "num_kv_heads": cfg.model.num_kv_heads,
        "d_ff": cfg.model.d_ff,
        "dropout": cfg.model.dropout,
        "max_seq_len": max_seq_len,
        "pad_token_id": tokenizer.pad_id,
        "tie_weights": cfg.model.tie_weights,
        "use_flash_attn": cfg.model.use_flash_attn,
    }

    log_interval = 50
    skipped_batches = 0
    # 监控累积器（吞吐 / 显存 / 窗口 loss 均值 / 窗口 grad_norm max）——
    # 口径与实现见 gleamlm/utils/meter.py，7 个训练脚本共用同一份。
    win = MetricWindow(device)
    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"SFT Epoch {epoch}", mininterval=3)

        for batch_idx, (input_ids, labels) in enumerate(pbar):
            win.start()
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            # 防线: 全 mask 批 (无监督 token) 会让 CE 产生 nan 并污染权重 → 跳过;
            # 预检已剔除病理样本, 此防线防未来数据管线回归
            if int((labels != -100).sum()) == 0:
                skipped_batches += 1
                continue

            with safe_autocast():
                logits, _, _, _ = model(input_ids)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                    ignore_index=-100,
                )

            denom, is_accum_step = accumulation_window(
                batch_idx, len(train_loader), accumulate_grad
            )
            loss = loss / denom
            scaler.scale(loss).backward()
            # 本微批 token = batch × seq（满长，与 pretrain 同式）
            win.stop(batch_size * max_seq_len)
            if is_accum_step:
                if lr_scheduler == "wsd":
                    lr_mult = get_lr_wsd(
                        global_step, decay_steps, warmup_ratio, stable_ratio, min_lr_ratio
                    )
                else:
                    lr_mult = get_lr_cosine(global_step, decay_steps, warmup_ratio, min_lr_ratio)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * lr_mult
                step_grad_norm = optimizer_step(
                    optimizer, scaler, parameters=model.parameters(), clip_grad=clip_grad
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
                    model.eval()
                    val_loss, val_ppl = evaluate_sft_loss(model, val_loader, device, shift=False)
                    model.train()
                    print(f"  Val step {global_step}: loss={val_loss:.4f}  ppl={val_ppl:.2f}")
                    emit_metric(split="val", step=global_step, loss=val_loss, ppl=val_ppl)

            batch_loss = loss.item() * denom  # 还原 /denom 缩放, 微批原始 loss
            epoch_loss += batch_loss
            n_batches += 1
            win.add_loss(batch_loss)

            if batch_idx % log_interval == log_interval - 1:
                if lr_scheduler == "wsd":
                    lr_mult = get_lr_wsd(
                        global_step, decay_steps, warmup_ratio, stable_ratio, min_lr_ratio
                    )
                else:
                    lr_mult = get_lr_cosine(global_step, decay_steps, warmup_ratio, min_lr_ratio)
                cur_lr = lr * lr_mult
                window_loss = win.loss
                pbar.set_postfix({"loss": f"{window_loss:.4f}", "lr": f"{cur_lr:.2e}"})
                # 哨兵指标行（契约见 gleamlm/utils/metrics.py）: 面板优先消费,
                # 不再依赖 tqdm 帧格式; step 用 global_step（跨 epoch 单调递增）。
                win.refresh_gpu()  # 显存按上报节奏采样（查询较重，不逐步查）
                emit_metric(
                    split="train",
                    step=global_step,
                    total=total_steps,
                    lr=cur_lr,
                    **win.emit_kwargs(),
                )
                win.reset()

        if win.batches:
            # 尾部残窗（本 epoch 末不足 log_interval 的微批）补记一点后清零,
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
                **win.emit_kwargs(),
            )
            win.reset()

        epoch_loss /= max(n_batches, 1)

        print(f"\n--- SFT Epoch {epoch} 生成评估 ---")
        model.eval()
        evaluate_generations(model, tokenizer, eval_prompts, "SFT 生成评估")
        # K8: per-epoch 模式 val 评估(仅 eval_interval=None 时每 epoch 末一次);
        # 正数走训练内 per-step 通道(此处跳过以免同 step 双点), ≤0 关闭评估
        if val_loader is not None and eval_interval is None:
            val_loss, val_ppl = evaluate_sft_loss(model, val_loader, device, shift=False)
            print(f"  Val epoch {epoch}: loss={val_loss:.4f}  ppl={val_ppl:.2f}")
            emit_metric(split="val", step=global_step, loss=val_loss, ppl=val_ppl)
        model.train()

        cur_lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {epoch}: train_loss={epoch_loss:.4f}, lr={cur_lr:.2e}")
        if skipped_batches:
            print(f"  跳过 {skipped_batches} 个全 mask 批 (无监督 token)")

        ckpt_name = f"sft_epoch_{epoch}.pt"
        torch.save(
            {
                "epoch": epoch,
                "global_step": global_step,
                "model_state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "train_loss": epoch_loss,
                "weight_decay": weight_decay,
                "_config": _ckpt_cfg,
            },
            os.path.join(save_dir, ckpt_name),
        )

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_path = os.path.join(save_dir, "sft_best.pt")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "weight_decay": weight_decay,
                    "_config": _ckpt_cfg,
                },
                best_path,
            )
            print(f"  Saved best SFT model (loss={epoch_loss:.4f}) -> {best_path}")

    print("\n" + "=" * 60)
    print("SFT 训练完成，最终生成评估")
    print("=" * 60)
    model.eval()
    evaluate_generations(model, tokenizer, eval_prompts, "SFT 生成评估")
    print(f"\nBest loss: {best_loss:.4f}")
    print(f"Models saved to: {save_dir}")


if __name__ == "__main__":
    from gleamlm.utils.logging_utils import setup_cli_logging

    setup_cli_logging()
    main()
