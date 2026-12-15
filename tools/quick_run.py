"""
GleamLM 快速训练 + 验证一体化脚本

三级规模，适合不同验证场景：

  Level 1 冒烟测试  (~30s):  验证代码能跑通，loss 是否下降
  Level 2 小规模跑  (~5min):  看模型是否在学，生成是否开始有语义
  Level 3 全量训练  (~小时): 正式训练获取可用模型

用法:
    python tools/quick_run.py --level 1 --variant nano
    python tools/quick_run.py --level 2 --variant lite
    python tools/quick_run.py --level 3 --variant pro
"""

import argparse
import subprocess
import sys
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def conda_env_usable(name):
    """探测 conda 环境是否可用：conda 未安装 / 环境不存在都算不可用。

    用于 --conda_env 的回退判断——默认值是本机环境名，他人 clone 后通常没有该环境，
    直接 conda run -n 会以 non-zero 退出，脚本开箱即失败。
    """
    try:
        r = subprocess.run(
            ["conda", "run", "-n", name, "python", "-c", ""],
            capture_output=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        # OSError 含 FileNotFoundError：conda 本身不在 PATH
        return False
    return r.returncode == 0


def run(cmd, desc, conda_env):
    launcher = ["conda", "run", "-n", conda_env, "python"] if conda_env else [sys.executable]
    command = launcher + cmd
    print(f"\n>>> {desc}\n  $ {subprocess.list2cmdline(command)}", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def prepare_small_data(data_dir, n_train, n_valid):
    for split, n in [("train", n_train), ("valid", n_valid)]:
        src = ROOT / "data/nano/pretrain" / f"{split}.txt"
        with src.open(encoding="utf-8") as f:
            lines = list(islice(f, n))
        if not any(line.strip() for line in lines):
            raise ValueError(f"{src} 前 {n} 行没有有效文本")
        (data_dir / src.name).write_text("".join(lines), encoding="utf-8")
        print(f"  {split}.txt: {len(lines)} 行")


def verify(ckpt_dir, data_dir, conda_env, max_batches=None, dataset="test"):
    model = str(ckpt_dir / "final.pt")
    cmd = [
        "-m",
        "tools.eval_runner",
        "--model",
        model,
        "--data_dir",
        str(data_dir),
        "--dataset",
        dataset,
        "--benchmarks",
        "ppl",
        "--batch_size",
        "4",
    ]
    if max_batches is not None:
        cmd.extend(["--max_batches", str(max_batches)])
    run(cmd, "PPL 评估", conda_env)
    run(
        ["-m", "gleamlm.inference.cli", "--model", model, "--prompt", "介绍一下你自己"],
        "生成样例",
        conda_env,
    )


def execute(args):
    ckpt_dir = ROOT / "checkpoints" / args.variant
    data_dir = ROOT / "data" / args.variant / "pretrain"
    if args.verify_only:
        verify(ckpt_dir, data_dir, args.conda_env, max_batches=50)
        return

    train = ["manual/pretrain.py", "--model", f"manual/configs/{args.variant}.yaml"]
    if args.level == 3:
        run(train, f"全量训练 ({args.variant})", args.conda_env)
        verify(ckpt_dir, data_dir, args.conda_env)
        return

    # 每次只清理自己创建的子目录，保留已有数据和其他并发任务的产物。
    data_root = ROOT / "data/smoke_splits"
    ckpt_root = ROOT / "checkpoints_smoke"
    data_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=data_root) as data, TemporaryDirectory(dir=ckpt_root) as ckpt:
        if args.level == 1:
            prepare_small_data(Path(data), 2000, 500)
            epochs, accumulate, max_batches = 2, 4, 30
        else:
            prepare_small_data(Path(data), 10000, 2000)
            epochs, accumulate, max_batches = 5, 8, 100
        train.extend(
            [
                "--data",
                str(Path(data) / "train.txt"),
                "--val_data",
                str(Path(data) / "valid.txt"),
                "--output_dir",
                ckpt,
                "--epochs",
                str(epochs),
                "--batch_size",
                "8",
                "--accumulate",
                str(accumulate),
                "--no-pbar",
            ]
        )
        run(train, f"训练 {epochs} epochs", args.conda_env)
        verify(Path(ckpt), Path(data), args.conda_env, max_batches, dataset="valid")


def main():
    parser = argparse.ArgumentParser(description="曜珑GleamLM 快速训练+验证")
    parser.add_argument(
        "--level",
        type=int,
        default=1,
        choices=[1, 2, 3],
        help="1=冒烟测试 2=小规模训练+验证 3=全量训练",
    )
    parser.add_argument(
        "--variant", type=str, choices=["nano", "lite", "pro"], default="nano", help="模型变体"
    )
    parser.add_argument("--verify_only", action="store_true", help="只验证已有模型，不训练")
    parser.add_argument(
        "--conda_env",
        type=str,
        default="dl2llm",
        help="conda 环境名 (默认: dl2llm；该环境不存在时自动回退到当前解释器，传空字符串则不用 conda)",
    )
    args = parser.parse_args()

    # 回退：指定的 conda 环境若不可用（他人 clone 后默认的 "dl2llm" 通常不存在），
    # 改用当前解释器直接运行，避免开箱即失败。显式指定且可用的环境不受影响。
    if args.conda_env and not conda_env_usable(args.conda_env):
        print(
            f"[!] conda 环境 '{args.conda_env}' 不可用，改用当前解释器直接运行。\n"
            f'    （指定其它环境: --conda_env <名称>；完全不使用 conda: --conda_env ""）'
        )
        args.conda_env = ""

    try:
        execute(args)
    except subprocess.CalledProcessError as exc:
        print(f"[!] 子命令失败，退出码 {exc.returncode}", file=sys.stderr)
        return exc.returncode if exc.returncode > 0 else 1
    except (OSError, ValueError) as exc:
        print(f"[!] {exc}", file=sys.stderr)
        return 1
    print("验证完成!" if args.verify_only else f"Level {args.level} 完成!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
