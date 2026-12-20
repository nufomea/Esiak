"""Kaggle 실행기 (게임 강화학습).  노트북에서는 이 스크립트만 호출한다 (코드는 git pull 로 갱신).

GPU 가 없으면 CPU 설정(configs/rl_cpu.json)으로 학습한다.

단계
----
train : --model memory | baseline | both (기본 memory: 기억 모델에 집중, 비교 모델은 나중에 따로).
        /kaggle/input 의 같은 모델 체크포인트(rl/<모델>/ckpt.pt) 중 update 가 가장 큰 것에서 이어서 학습하고
        /kaggle/working/rl/<모델>/ckpt.pt 에 저장한다.  시간 제한(기본 11시간)이 되면 저장 후 정상 종료.
        한 모델이면 CPU 코어를 모두 쓴다.  both 는 두 모델을 동시에 학습한다 (CPU: 코어를 반씩, GPU 2 개: 하나씩).
        로그: rl/<모델>/train.log (화면에도 같이 출력), 학습 곡선: rl/<모델>/train_curves.png (저장할 때마다 갱신)
        학습이 끝나면 모델마다 플레이 영상(rl/<모델>/play.gif, 연속 3 세션)을 만든다 (--no_video 로 끔).
        다음 세션에서는 이전 버전의 출력을 입력(Add Input)으로 붙이고 다시 실행하면 이어서 학습한다.
eval  : 메인 파라미터 고정, 기억 신경망만 갱신하며 평가 → rl/<모델>/eval*.json
        (기억 모델은 기억 기록을 끈 결과 eval_nomem.json 도 함께).
video : 플레이 영상 GIF. 연속 세션 여러 개를 한 영상으로 (--video_sessions 6, --fps 2 면 더 천천히).

예) python kaggle/run.py --stage train
    python kaggle/run.py --stage eval --sessions 300
    python kaggle/run.py --stage video --video_sessions 6 --fps 2 --real_only
그 밖의 인자는 scripts/train_rl.py (train), scripts/eval_rl.py (eval), scripts/play_video.py (video) 로 전달된다.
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


def run_tee(cmd: list[str], log_path: str) -> None:
    """명령을 실행하며 출력을 화면과 로그 파일에 함께 쓴다 (이어서 학습하면 로그 파일 뒤에 이어 붙임)."""
    print("$", " ".join(cmd), f"| tee -a {log_path}", flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    with open(log_path, "a", encoding="utf-8") as log:
        p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        code = p.wait()
    if code:
        raise subprocess.CalledProcessError(code, cmd)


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


def default_config() -> str:
    import torch

    return "configs/rl_gpu.json" if torch.cuda.is_available() else "configs/rl_cpu.json"


def stage_rl(args) -> None:
    import torch

    names = rl_models(args)
    outs = {n: rl_prepare(n, args.fresh) for n in names}
    n_gpu = torch.cuda.device_count()
    cpu = n_gpu == 0
    cores = os.cpu_count() or 1
    if len(names) == 2 and (n_gpu >= 2 or cpu):
        # 두 모델을 동시에: GPU 2 개면 하나씩, CPU 면 코어를 반씩 나눠서.  로그는 파일로.
        procs = []
        for i, n in enumerate(names):
            cmd = rl_cmd(n, outs[n], args, args.hours)
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            if cpu:
                threads = max(1, cores // 2)
                cmd += ["--device", "cpu", "--threads", str(threads)]
                env.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
                where = f"CPU {threads} 스레드"
            else:
                env["CUDA_VISIBLE_DEVICES"] = str(i)
                where = f"GPU {i}"
            log = open(os.path.join(outs[n], "train.log"), "a", encoding="utf-8")
            print(f"$ [{where}]", " ".join(cmd), f"> {log.name}", flush=True)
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
            cmd = rl_cmd(n, outs[n], args, args.hours / len(names))
            if cpu:  # 한 모델에 코어를 모두
                cmd += ["--device", "cpu", "--threads", str(cores)]
            run_tee(cmd, os.path.join(outs[n], "train.log"))
    if not args.no_video:  # 학습이 끝나면 모델마다 플레이 영상 하나씩
        args.train_args = []
        stage_video(args)


def latest_ckpt(name: str) -> str | None:
    local = os.path.join(RL_DIR, name, "ckpt.pt")
    cands = glob.glob(os.path.join(INPUT, "**", "rl", name, "ckpt.pt"), recursive=True)
    if os.path.exists(local):
        cands.append(local)
    return max(cands, key=rl_update) if cands else None


def stage_rl_eval(args) -> None:
    for n in rl_models(args):
        ckpt = latest_ckpt(n)
        if ckpt is None:
            print(f"[kaggle] {n}: 체크포인트가 없어 평가를 건너뜀")
            continue
        out_dir = os.path.join(RL_DIR, n)
        os.makedirs(out_dir, exist_ok=True)
        base = ["--ckpt", ckpt, "--sessions", str(args.eval_sessions), *args.train_args]
        py("scripts/eval_rl.py", *base, "--out", os.path.join(out_dir, "eval_mem.json" if n == "memory" else "eval.json"))
        if n == "memory":  # 기억 기록을 끈 결과 (기억 효과 확인)
            py("scripts/eval_rl.py", *base, "--no_memory_write", "--out", os.path.join(out_dir, "eval_nomem.json"))


def stage_video(args) -> None:
    for n in rl_models(args):
        ckpt = latest_ckpt(n)
        if ckpt is None:
            print(f"[kaggle] {n}: 체크포인트가 없어 영상을 건너뜀")
            continue
        out_dir = os.path.join(RL_DIR, n)
        os.makedirs(out_dir, exist_ok=True)
        py("scripts/play_video.py", "--ckpt", ckpt, "--fps", str(args.fps), "--sessions", str(args.video_sessions),
           "--out", os.path.join(out_dir, "play.gif"), *args.train_args)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["train", "eval", "video"], required=True)
    ap.add_argument("--model", dest="rl_model", choices=["memory", "baseline", "both"], default="memory")
    ap.add_argument("--config", dest="rl_config", default=None,
                    help="기본: GPU 가 있으면 configs/rl_gpu.json, 없으면 configs/rl_cpu.json")
    ap.add_argument("--hours", type=float, default=11.0, help="학습 시간 제한 (Kaggle 세션은 최대 12시간)")
    ap.add_argument("--fresh", action="store_true", help="체크포인트를 무시하고 처음부터 학습")
    ap.add_argument("--sessions", dest="eval_sessions", type=int, default=300, help="평가 세션 수")
    ap.add_argument("--video_sessions", type=int, default=3, help="플레이 영상에 이어 붙일 연속 세션 수")
    ap.add_argument("--fps", type=float, default=8.0, help="플레이 영상 재생 속도")
    ap.add_argument("--no_video", action="store_true", help="학습 후 플레이 영상을 만들지 않음")
    args, rest = ap.parse_known_args()
    args.train_args = rest
    args.rl_config = args.rl_config or default_config()
    {"train": stage_rl, "eval": stage_rl_eval, "video": stage_video}[args.stage](args)


if __name__ == "__main__":
    main()
