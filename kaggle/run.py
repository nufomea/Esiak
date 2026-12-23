"""Kaggle 실행기.  노트북에서는 이 스크립트만 호출한다 (코드는 git pull 로 갱신).

stage
-----
maze    : (기본) 트랜스포머 + PPO 로 64×64 미로 탈출 학습 (9×9 시야, 프레임 16 + 행동 16 토큰, 경로 길이 커리큘럼).
          출력 /kaggle/working/runs/maze4/ (ckpt.pt, metrics.json, loss.png, clear.png, clear_frames.png, play.gif, train.log).
          /kaggle/input 에 이전 출력(runs/maze4/ckpt.pt)이 있으면 이어서 학습.
rl      : ViT + PPO 로 네 막대 퐁 클리어 학습.  출력 /kaggle/working/runs/rl/
          (ckpt.pt, metrics.json, loss.png, clear.png, clear_frames.png, play.gif, train.log).
          /kaggle/input 에 이전 출력(runs/rl/ckpt.pt)이 있으면 이어서 학습.  --hours 시간이 되면 저장 후 끝.
train   : (기억 검증용 지도학습) --model memory | nomem | full | all (기본 memory).
          memory = 기억 모델, nomem = 기억 없음(같은 어텐션 창), full = 기억 없이 전체 어텐션(상한 기준선).
          /kaggle/input 에 같은 모델의 이전 출력(runs/<모델>/ckpt.pt)이 있으면 step 이 가장 큰 것에서 이어서 학습.
          --hours 시간(기본 11)이 되면 저장 후 끝.  all 은 세 모델을 동시에 학습 (CPU 코어를 나눠 씀).
          출력: /kaggle/working/runs/<모델>/ (ckpt.pt, metrics.json, curves.png, train.log)
compare : /kaggle/working/runs 의 모든 모델 마지막 평가를 표로 출력 + runs/compare.png (규칙 변경 뒤 적응 곡선)

예) python kaggle/run.py --stage maze --hours 11
    python kaggle/run.py --stage rl --hours 11
    python kaggle/run.py --stage train --model all --hours 11
그 밖의 인자는 scripts/maze.py (maze), scripts/rl.py (rl) 또는 scripts/train.py (train) 로 전달된다 (예: --d_model 192 --n_layers 4).
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("ESIAK_KAGGLE_WORKING", "/kaggle/working")
INPUT = os.environ.get("ESIAK_KAGGLE_INPUT", "/kaggle/input")
RUNS = os.path.join(WORK, "runs")
MODELS = {"memory": [], "nomem": ["--memory", "false"], "full": ["--memory", "false", "--window", "0"]}


def ckpt_step(path: str) -> int:
    import torch

    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return int(ck.get("step", ck.get("update", -1)))
    except Exception as e:
        print(f"[kaggle] 체크포인트를 읽지 못함: {path} ({e})")
        return -1


def prepare(name: str) -> str:
    out = os.path.join(RUNS, name)
    os.makedirs(out, exist_ok=True)
    cands = [p for p in glob.glob(os.path.join(INPUT, "**", "runs", name, "ckpt.pt"), recursive=True)]
    if cands and not os.path.exists(os.path.join(out, "ckpt.pt")):
        best = max(cands, key=ckpt_step)
        print(f"[kaggle] {name}: 이어서 학습 ← {best}")
        for f in os.listdir(os.path.dirname(best)):
            shutil.copy(os.path.join(os.path.dirname(best), f), out)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", default="maze", choices=["maze", "rl", "train", "compare"])
    p.add_argument("--model", default="memory", choices=[*MODELS, "all"])
    p.add_argument("--hours", type=float, default=11.0)
    a, rest = p.parse_known_args()
    if a.stage == "compare":
        runs = sorted(d for d in glob.glob(os.path.join(RUNS, "*")) if os.path.exists(os.path.join(d, "metrics.json")))
        subprocess.run([sys.executable, os.path.join(REPO, "scripts", "compare.py"), *runs,
                        "--out", os.path.join(RUNS, "compare.png")], check=True)
        return
    if a.stage in ("rl", "maze"):
        name = "maze4" if a.stage == "maze" else a.stage  # 4채널 결과를 기존 5채널 결과와 분리
        names, jobs = [name], {name: (a.stage + ".py", [])}
    else:
        names = list(MODELS) if a.model == "all" else [a.model]
        jobs = {n: ("train.py", MODELS[n]) for n in names}
    threads = max(1, (os.cpu_count() or 4) // len(names))
    procs = []
    for name in names:
        out = prepare(name)
        script, extra = jobs[name]
        cmd = [sys.executable, "-u", os.path.join(REPO, "scripts", script), "--out", out,
               "--minutes", str(a.hours * 60), "--threads", str(threads), *extra, *rest]
        print("$", " ".join(cmd), flush=True)
        log = open(os.path.join(out, "train.log"), "a", encoding="utf-8")
        procs.append((name, subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             text=True, bufsize=1), log))
    # 출력은 모델 이름을 붙여 화면과 로그 파일에 함께 쓴다
    import selectors

    sel = selectors.DefaultSelector()
    for name, pr, log in procs:
        sel.register(pr.stdout, selectors.EVENT_READ, (name, log))
    open_count = len(procs)
    while open_count:
        for key, _ in sel.select():
            name, log = key.data
            line = key.fileobj.readline()
            if not line:
                sel.unregister(key.fileobj)
                open_count -= 1
                continue
            sys.stdout.write(f"[{name}] {line}" if len(names) > 1 else line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
    codes = [pr.wait() for _, pr, _ in procs]
    if any(codes):
        raise SystemExit(f"학습 실패: {codes}")
    if len(names) > 1:
        sys.argv = [sys.argv[0], "--stage", "compare"]
        main()


if __name__ == "__main__":
    main()
