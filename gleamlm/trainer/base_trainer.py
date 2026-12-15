"""Pre-training shared utilities — atomic building blocks for training scripts.

Design principle: each function does ONE thing. Training loop control lives in
manual/*.py scripts, not here. This avoids the "big ball of mud" pattern where
a single train_one_epoch() bundles AMP + DDP + accumulation + logging — making
it impossible to partially reuse.

Functions are grouped by concern:
  - Reproducibility: set_seed
  - AMP:            create_scaler, optimizer_step
  - Distributed:    ddp_setup, ddp_cleanup
  - Eval:           evaluate, evaluate_sft_loss
  - Persistence:    save_checkpoint, load_checkpoint
"""

from __future__ import annotations

import logging
import math
import os
import random
import sys
from typing import Any, cast

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.data import DataLoader

from gleamlm.inference.generate import generate_response
from gleamlm.models.model import GleamLMModel
from gleamlm.tokenizer.tokenizer import BBPETokenizer
from gleamlm.utils.torch_utils import safe_autocast

logger = logging.getLogger(__name__)


def accumulation_window(batch_idx: int, num_batches: int, accumulate: int) -> tuple[int, bool]:
    """Return the micro-batch count and update flag for this epoch-local group."""
    offset = batch_idx % accumulate
    size = min(accumulate, num_batches - (batch_idx - offset))
    return size, offset + 1 == size


# Reproducibility


def set_seed(seed: int) -> None:
    """Fixed random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# AMP: 前向/反向用 BF16/FP16 计算，梯度回缩 FP32。
# BF16 保留 8 位指数不丢量级；GradScaler 解决 FP16 underflow。


def create_scaler() -> torch.GradScaler:
    """AMP GradScaler with CPU fallback (compatible with PyTorch 1.x / 2.x)."""
    if hasattr(torch.amp, "GradScaler"):
        # 注解用顶层 torch.GradScaler（两版 stub 均可解析）；cast 目标取 cuda 子类：
        # 旧 stub 下消 Any（strict 禁裸 any 返回），新 stub 下为父→子窄化（非冗余）
        return cast(
            "torch.cuda.amp.GradScaler",
            torch.amp.GradScaler("cuda" if torch.cuda.is_available() else "cpu"),
        )
    return torch.cuda.amp.GradScaler()  # pyright: ignore[reportDeprecated]


# 梯度累积: 等效 batch = micro_batch × accumulate_grad，省显存；
# loss 需除以 accumulate_grad 归一化 (PyTorch 默认求和)。


# AMP 更新顺序不可打乱: unscale → clip → step → update → zero_grad。
# clip 必须在 unscale 之后，否则阈值作用于 ×scale 的梯度会失准。
def optimizer_step(
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    parameters: Any | None = None,
    clip_grad: float | None = None,
) -> float | None:
    """Atomic AMP update: unscale → clip → step → update → zero_grad.

    Args:
        optimizer:  AdamW (or any torch optimizer)
        scaler:     torch.amp.GradScaler
        parameters: model.parameters() for grad clipping (optional).
                    If None, clips optimizer's first param group params.
        clip_grad:  max grad norm. None or 0 → skip clipping.

    Returns:
        裁剪前的梯度总范数（K4: 面板 grad_norm 曲线数据源）；未启用裁剪时为 None。
    """
    scaler.unscale_(optimizer)
    grad_norm = None
    if clip_grad and clip_grad > 0:
        params = parameters if parameters is not None else optimizer.param_groups[0]["params"]
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, clip_grad))
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
    return grad_norm


# DDP: torchrun 设置 LOCAL_RANK/RANK/WORLD_SIZE 等环境变量；
# 必须 set_device(local_rank) 绑定各自 GPU，否则全部挤在 cuda:0。


def build_optimizer_param_groups(
    model: nn.Module,
    weight_decay: float,
    *,
    wd_exclude_embedding: bool = True,
    wd_exclude_norm: bool = True,
) -> list[dict[str, Any]]:
    """构造带 weight-decay 分组的优化器参数组。

    工业实践（SmolLM3 / Megatron / OLMo2 一致）: embedding 与 norm 权重
    不应施加 weight decay ——
      - embedding 去 wd 提升训练稳定性（norm 自然稳定，见 OLMo2 / SmolLM3）
      - norm/bias 是 1-D 参数，wd 只对矩阵作用显著（Megatron 默认跳过
        len==1 参数）
    其余矩阵权重（W_q/k/v/o、W_gate/up/down）正常加 wd。

    用法:
        groups = build_optimizer_param_groups(model, weight_decay=0.1)
        optimizer = torch.optim.AdamW(groups, lr=..., betas=(0.9, 0.95))
    """
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        skip = False
        if (
            wd_exclude_embedding
            and "embed" in name
            or wd_exclude_norm
            and (param.ndim <= 1 or "norm" in name)
        ):
            skip = True
        (no_decay if skip else decay).append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    # 无参数时返回空组（非空模型下不会发生，防御性处理）
    return [g for g in groups if g["params"]]


def ddp_setup() -> None:
    """Initialize DDP process group. Call once at script start when LOCAL_RANK is set."""
    # Windows 无 NCCL (gloo 仅支持 CPU 梯度同步，多卡 CUDA 训练请用 Linux)
    backend = "gloo" if sys.platform == "win32" else "nccl"
    dist.init_process_group(backend=backend)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def ddp_cleanup() -> None:
    """Destroy DDP process group. Call in finally block or at script end."""
    dist.destroy_process_group()


def is_main_process() -> bool:
    """True if rank 0 or running outside DDP."""
    return not dist.is_initialized() or dist.get_rank() == 0


# Evaluation


@torch.no_grad()
def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    pad_token_id: int = 0,
    world_size: int = 1,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Validate and return (avg_loss, ppl). Aggregates across DDP ranks.

    max_batches: 最多抽查多少个 batch；None = 完整 valid 集。
    全量验证在训练结束后单独做。
    """
    torch.cuda.empty_cache()

    from gleamlm.evaluation.ppl import _compute_raw_loss

    total_loss, total_tokens, _ = _compute_raw_loss(
        model, val_loader, device, pad_token_id, max_batches
    )

    if world_size > 1 and dist.is_initialized():
        t_loss = torch.tensor(total_loss, device=device)
        t_tokens = torch.tensor(total_tokens, device=device)
        dist.all_reduce(t_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(t_tokens, op=dist.ReduceOp.SUM)
        total_loss = t_loss.item()
        total_tokens = int(t_tokens.item())

    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(avg_loss)
    return avg_loss, ppl


# Checkpoint 必须含 model + optimizer + scaler + step：
# 只存权重会重置 LR 调度与 Adam 动量，续训 loss 会跳；
# _config 供下游精确重建模型结构。


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    path: str,
    step: int,
    epoch: int = 0,
    world_size: int = 1,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save training checkpoint with model + optimizer + scaler state.

    Args:
        model:      raw model (not DDP-wrapped). Caller must unwrap if needed.
        optimizer:  AdamW optimizer
        scaler:     AMP GradScaler
        path:       save path
        step:       global training step
        epoch:      current epoch number
        world_size: >1 if DDP (used to unwrap DDP modules internally)
        extra:      additional dict to merge (e.g. _config, loss, val_loss)
    """
    sd = model.module.state_dict() if world_size > 1 else model.state_dict()  # type: ignore[union-attr]
    state_dict: dict[str, Any] = {
        "step": step,
        "epoch": epoch,
        "model_state_dict": sd,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
    }
    if extra:
        state_dict.update(extra)
    torch.save(state_dict, path)


def load_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    path: str,
    device: torch.device,
    world_size: int = 1,
) -> dict[str, Any]:
    """Load training checkpoint. Returns {step, epoch, ...} for resume.

    Handles both old keys (optimizer_state_dict / scaler_state_dict) and
    new keys (optimizer / scaler) for backward compatibility.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)

    if world_size > 1:
        model.module.load_state_dict(ckpt["model_state_dict"])  # type: ignore[union-attr]
    else:
        model.load_state_dict(ckpt["model_state_dict"])

    opt_key = "optimizer_state_dict" if "optimizer_state_dict" in ckpt else "optimizer"
    if opt_key in ckpt:
        optimizer.load_state_dict(ckpt[opt_key])

    scl_key = "scaler_state_dict" if "scaler_state_dict" in ckpt else "scaler"
    if scl_key in ckpt:
        scaler.load_state_dict(ckpt[scl_key])

    return {
        "step": ckpt.get("step", ckpt.get("global_step", 0)),
        "epoch": ckpt.get("epoch", 0),
        "batch": ckpt.get("batch", 0),
    }


# 生成评估（SFT / DPO 共用）


def evaluate_generations(
    model: GleamLMModel,
    tokenizer: BBPETokenizer,
    prompts: list[str],
    title: str = "生成评估",
) -> list[tuple[str, str]]:
    """用一组 prompt 做推理评估，打印结果并返回 (prompt, response) 对。"""
    model.eval()
    logger.info("\n" + "=" * 60)
    logger.info(title)
    logger.info("=" * 60)
    results: list[tuple[str, str]] = []
    for prompt in prompts:
        response = generate_response(model, tokenizer, prompt)
        results.append((prompt, response))
        logger.info(f"\n[User] {prompt}")
        logger.info(f"[Assistant] {response}")
        logger.info("-" * 40)
    return results


# SFT held-out 验证（K8）：面板 val 曲线的数据源


@torch.no_grad()
def evaluate_sft_loss(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    *,
    shift: bool,
) -> tuple[float, float]:
    """SFT val：按监督 token 加权的 mask CE → (avg_loss, ppl)。

    shift 显式声明位移约定——两条 SFT 轨相反, 用错会双重位移致 val 全错:
    - shift=False: 数据集内已位移。core SFT（gleamlm/data/sft_data.py:
      input_ids=full[:-1], labels=full[1:]），训练 loss 同位对齐同款。
    - shift=True: 数据集未位移、循环内位移。LoRA（manual/sft_lora.py:
      collate 同位对齐, 训练循环 logits[:, :-1] ↔ labels[:, 1:]）。
    其余口径与训练一致（ignore_index=-100 的 mask CE、无 label smoothing、
    bf16 autocast）—— train/val 同口径是硬约束（防 K1 类口径差被误读成
    过拟合）。全 mask 批与训练侧同防线跳过。
    """
    criterion = nn.CrossEntropyLoss(reduction="sum", ignore_index=-100)
    total_loss = 0.0
    total_tokens = 0
    for input_ids, labels in data_loader:
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        if int((labels != -100).sum()) == 0:
            continue  # 无监督 token 的批：跳过（与训练循环同一防线）
        with safe_autocast():
            logits, _, _, _ = model(input_ids)
            if shift:
                pred_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
                targets = labels[:, 1:].reshape(-1)
            else:
                pred_logits = logits.reshape(-1, logits.size(-1))
                targets = labels.reshape(-1)
            loss = criterion(pred_logits, targets)
        total_loss += loss.item()
        total_tokens += int((targets != -100).sum())
    if total_tokens == 0:
        # 空 val 集（val_data 为空文件 / 全部批被 precheck 剔除）若不报错,
        # 会返回 (0.0, 1.0) —— 面板上显示成「完美模型」而不是「取数失败」,
        # 属 J1 同族静默失败。与 evaluate_dpo_loss 的守卫对齐。
        raise ValueError("SFT val 集为空（无监督 token）: 检查 val_data 与数据集 precheck")
    avg_loss = total_loss / total_tokens
    return avg_loss, math.exp(avg_loss)


# 显存: 参数 2B + 梯度 2B + Adam 状态 12B (每参数 bytes)；
# 激活值是最大占位者——checkpointing 省的是激活值不是参数。
