"""Regression tests for accumulation, pretraining offsets and validation coverage."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DistributedSampler

from gleamlm.trainer.base_trainer import accumulation_window
from gleamlm.utils.config import ModelConfig
from manual import pretrain


@pytest.mark.parametrize(("limit", "count"), [(None, 7), (2, 4)])
def test_validation_matches_single_process(monkeypatch, limit, count):
    """Rank 0 must see the same ordered prefix, including a partial last batch."""
    args = SimpleNamespace(val_data="valid", batch_size=2, num_workers=0)
    data = [{"input_ids": torch.tensor([i]), "labels": torch.tensor([1])} for i in range(7)]
    monkeypatch.setattr(pretrain, "tokenize_and_group", lambda *args: data)
    seen = []

    def model(ids):
        seen.extend(ids.flatten().tolist())
        logits = torch.stack((torch.zeros_like(ids), ids), dim=-1).float()
        return logits, None, None, None

    def run():
        loader = pretrain._build_validation_loader(args, None, 1)
        seen.clear()
        metrics = pretrain.evaluate(model, loader, torch.device("cpu"), max_batches=limit)
        assert seen == list(range(count))
        return metrics

    baseline = run()
    monkeypatch.setattr(pretrain.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(pretrain.dist, "get_world_size", lambda: 4)
    monkeypatch.setattr(pretrain.dist, "get_rank", lambda: 0)
    assert run() == pytest.approx(baseline)
    monkeypatch.setattr(pretrain.dist, "get_rank", lambda: 1)
    monkeypatch.setattr(pretrain, "tokenize_and_group", lambda *args: pytest.fail("nonzero rank"))
    assert pretrain._build_validation_loader(args, None, 1) is None


@pytest.mark.parametrize(("batches", "accumulate"), [(6, 4), (3, 8), (8, 4), (5, 1)])
def test_accumulation_matches_group_mean(batches, accumulate):
    weight = torch.tensor(1.0, requires_grad=True)
    values = torch.arange(1, batches + 1, dtype=torch.float32)
    updates = []
    for idx, value in enumerate(values):
        size, last = accumulation_window(idx, batches, accumulate)
        (weight * value / size).backward()
        if last:
            updates.append(weight.grad.item())
            weight.grad = None
    assert updates == pytest.approx([chunk.mean().item() for chunk in values.split(accumulate)])
    assert weight.grad is None


def test_resume_two_ranks_and_legacy_checkpoint():
    # 69 samples padded to 70, with a partial fifth batch on each rank.
    samplers = [DistributedSampler(range(69), 2, rank, seed=42) for rank in range(2)]
    for sampler in samplers:
        sampler.set_epoch(1)
    ckpt = dict(epoch=1, batch=4, consumed_train_samples=72, acc=1)
    assert pretrain._resume_position(ckpt, 70, 16) == (4, 134)
    ckpt.pop("consumed_train_samples")
    assert pretrain._resume_position(ckpt, 70, 16) == (4, 134)
    ckpt.update(epoch_consumed_samples=64, epoch_size=70, consumed_train_samples=134)
    skip, total = pretrain._resume_position(ckpt, 70, 16)
    assert (skip, total) == (4, 134)
    # With one rank the same shuffled prefix consumes 8 batches, not 4.
    single = DistributedSampler(range(69), 1, 0, seed=42)
    single.set_epoch(1)
    skip_single, total = pretrain._resume_position(ckpt, 69, 8)
    remaining = [i for pair in zip(*samplers, strict=True) for i in pair][skip * 16 :]
    assert list(single)[skip_single * 8 :] == remaining[:-1]  # omit DDP padding
    with pytest.raises(ValueError, match="batch_size"):
        pretrain._resume_position(ckpt, 70, 12)
    ckpt.update(epoch_consumed_samples=70, consumed_train_samples=140)
    assert pretrain._resume_position(ckpt, 70, 16) == (5, 140)


def test_pretrain_resume_matches_uninterrupted(tmp_path, monkeypatch):
    """Two epochs, each with a 4+2 split and a short last micro-batch."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(pretrain, "wandb", None)
    tokenizer = SimpleNamespace(get_vocab_size=lambda: 32, pad_id=0, eos_id=2)
    monkeypatch.setattr(pretrain.BBPETokenizer, "load", lambda path: tokenizer)
    data = [
        {"input_ids": torch.arange(i, i + 4), "labels": torch.arange(i + 1, i + 5)}
        for i in range(3, 14)
    ]
    monkeypatch.setattr(pretrain, "tokenize_and_group", lambda *args: data)
    config = ModelConfig(
        d_model=64,
        d_ff=128,
        num_layers=1,
        num_heads=2,
        num_kv_heads=1,
        max_seq_len=4,
        dropout=0.0,
        use_flash_attn=False,
    )
    args = SimpleNamespace(
        tokenizer_path="",
        compile=False,
        data="",
        seed=42,
        batch_size=2,
        num_workers=0,
        eval_interval=100,
        val_data=None,
        tensorboard=False,
        weight_decay=0.01,
        lr=0.001,
        resume=None,
        epochs=2,
        accumulate=4,
        pbar=False,
        output_dir=tmp_path / "full",
        lr_scheduler="cosine",
        warmup_ratio=0.0,
        min_lr_ratio=0.1,
        label_smoothing=0.0,
        z_loss=0.0,
        clip=1.0,
        save_interval=1,
        log_interval=100,
    )
    pretrain.train(args, config)
    for step, (batch, offset, total) in enumerate(
        [(4, 8, 8), (6, 11, 11), (4, 8, 19), (6, 11, 22)], start=1
    ):
        state = torch.load(tmp_path / "full" / f"step_{step}.pt", weights_only=False)
        assert (state["batch"], state["epoch_consumed_samples"]) == (batch, offset)
        assert state["consumed_train_samples"] == total
        assert state["acc"] == 0
    expected = torch.load(tmp_path / "full/final.pt", weights_only=False)
    for step in (2, 3):
        args.resume = tmp_path / "full" / f"step_{step}.pt"
        args.output_dir = tmp_path / f"resume_{step}"
        pretrain.train(args, config)
        actual = torch.load(args.output_dir / "final.pt", weights_only=False)
        assert actual["step"] == expected["step"] == 4
        for name, value in expected["model_state_dict"].items():
            assert torch.equal(actual["model_state_dict"][name], value), name
