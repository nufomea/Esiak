"""Kaggle 실행기 (게임 강화학습).  노트북에서는 이 스크립트만 호출한다 (코드는 git pull 로 갱신).

단계 (GPU 세션, T4 x2 권장)
----
train : --model memory | baseline | both (기본 both).
        /kaggle/input 의 같은 모델 체크포인트(rl/<모델>/ckpt.pt) 중 update 가 가장 큰 것에서 이어서 학습하고
        /kaggle/working/rl/<모델>/ckpt.pt 에 저장한다.  시간 제한(기본 11시간)이 되면 저장 후 정상 종료.
        both 는 GPU 가 2 개면 두 모델을 GPU 하나씩 동시에, 아니면 시간을 반씩 나눠 차례로 학습한다.
        다음 세션에서는 이전 버전의 출력을 입력(Add Input)으로 붙이고 다시 실행하면 이어서 학습한다.
eval  : 메인 파라미터 고정, 기억 신경망만 갱신하며 평가 → rl/<모델>/eval*.json
        (기억 모델은 기억 기록을 끈 결과 eval_nomem.json 도 함께).

예) python kaggle/run.py --stage train
    python kaggle/run.py --stage train --model memory --n_envs 64
    python kaggle/run.py --stage eval --sessions 300
그 밖의 인자는 scripts/train_rl.py (train) 또는 scripts/eval_rl.py (eval) 로 전달된다.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("ESIAK_KAGGLE_WORKING", "/kaggle/working")  # 환경변수는 로컬 시험용
INPUT = os.environ.get("ESIAK_KAGGLE_INPUT", "/kaggle/input")


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REPO)


def py(script: str, *args: str) -> None:
    run([sys.executable, os.path.join(REPO, script), *args])


RL_DIR = os.path.join(WORK, "rl")


def rl_update(path: str) -> int:
    import torch

    try:
        return int(torch.load(path, map_location="cpu", weights_only=False, mmap=True).get("update", -1))
    except Exception as e:
        print(f"[kaggle] 체크포인트를 읽지 못해 건너뜀: {path} ({e})")
        return -1


def rl_models(args) -> list[str]:
    return ["memory", "baseline"] if args.rl_model == "both" else [args.rl_model]


def rl_prepare(name: str, fresh: bool) -> str:
    """이어서 학습할 체크포인트(입력 중 update 최대)를 작업 폴더로 복사하고 출력 폴더를 반환."""
    out = os.path.join(RL_DIR, name)
    os.makedirs(out, exist_ok=True)
    local = os.path.join(out, "ckpt.pt")
    cands = glob.glob(os.path.join(INPUT, "**", "rl", name, "ckpt.pt"), recursive=True)
    if os.path.exists(local):
        cands.append(local)
    if cands and not fresh:
        best = max(cands, key=rl_update)
        print(f"[kaggle] {name}: 이어서 학습할 체크포인트 {best} (update {rl_update(best)})")
        if best != local:
            shutil.copy2(best, local)
    else:
        print(f"[kaggle] {name}: 체크포인트 없음 → 처음부터 학습")
    return out


def rl_cmd(name: str, out: str, args, hours: float) -> list[str]:
    cmd = [sys.executable, os.path.join(REPO, "scripts/train_rl.py"), "--config", args.rl_config,
           "--out_dir", out, "--time_limit_hours", str(hours),
           "--use_memory", "true" if name == "memory" else "false"]
    if args.fresh:
        cmd += ["--resume", "false"]
    return cmd + args.train_args


def stage_rl(args) -> None:
    import torch

    names = rl_models(args)
    outs = {n: rl_prepare(n, args.fresh) for n in names}
    n_gpu = torch.cuda.device_count()
    if len(names) == 2 and n_gpu >= 2:
        procs = []
        for i, n in enumerate(names):  # GPU 하나씩 동시에 학습, 로그는 파일로
            cmd = rl_cmd(n, outs[n], args, args.hours)
            log = open(os.path.join(outs[n], "train.log"), "a", encoding="utf-8")
            print(f"$ CUDA_VISIBLE_DEVICES={i}", " ".join(cmd), f"> {log.name}", flush=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), PYTHONUNBUFFERED="1")
            procs.append((n, subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)))
        codes = {n: p.wait() for n, p in procs}
        for n in names:
            print(f"----- {n} (마지막 로그) -----")
            with open(os.path.join(outs[n], "train.log"), encoding="utf-8") as f:
                print("".join(f.readlines()[-12:]))
        if any(codes.values()):
            raise SystemExit(f"[kaggle] 학습 실패: {codes}")
    else:
        for n in names:
            run(rl_cmd(n, outs[n], args, args.hours / len(names)))


def stage_rl_eval(args) -> None:
    for n in rl_models(args):
        local = os.path.join(RL_DIR, n, "ckpt.pt")
        cands = glob.glob(os.path.join(INPUT, "**", "rl", n, "ckpt.pt"), recursive=True)
        if os.path.exists(local):
            cands.append(local)
        if not cands:
            print(f"[kaggle] {n}: 체크포인트가 없어 평가를 건너뜀")
            continue
        ckpt = max(cands, key=rl_update)
        out_dir = os.path.join(RL_DIR, n)
        os.makedirs(out_dir, exist_ok=True)
        base = ["--ckpt", ckpt, "--sessions", str(args.eval_sessions), *args.train_args]
        py("scripts/eval_rl.py", *base, "--out", os.path.join(out_dir, "eval_mem.json" if n == "memory" else "eval.json"))
        if n == "memory":  # 기억 기록을 끈 결과 (기억 효과 확인)
            py("scripts/eval_rl.py", *base, "--no_memory_write", "--out", os.path.join(out_dir, "eval_nomem.json"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "eval"], required=True)
    ap.add_argument("--model", dest="rl_model", choices=["memory", "baseline", "both"], default="both")
    ap.add_argument("--config", dest="rl_config", default="configs/rl_gpu.json")
    ap.add_argument("--hours", type=float, default=11.0, help="학습 시간 제한 (Kaggle 세션은 최대 12시간)")
    ap.add_argument("--fresh", action="store_true", help="체크포인트를 무시하고 처음부터 학습")
    ap.add_argument("--sessions", dest="eval_sessions", type=int, default=300, help="평가 세션 수")
    args, rest = ap.parse_known_args()
    args.train_args = rest
    {"train": stage_rl, "eval": stage_rl_eval}[args.stage](args)


if __name__ == "__main__":
    main()
