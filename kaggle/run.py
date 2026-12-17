"""Kaggle 실행기.  노트북에서는 이 스크립트만 호출한다 (코드는 git pull 로 갱신).

단계
----
1) data  (CPU 세션 권장, 인터넷 필요)
     코퍼스 수집 → 토크나이저 학습 → 토큰 샤드 생성 → /kaggle/working/esiak_data 에 저장.
     세션이 끝나면 노트북 출력(Output)을 "New Dataset" 으로 만들어 학습 노트북의 입력으로 붙인다.
2) train (GPU 세션, T4 권장)
     /kaggle/input 아래에서 토큰 샤드·토크나이저·가장 최근 체크포인트를 자동으로 찾아 이어서 학습한다.
     시간 제한(기본 11시간)이 되면 체크포인트를 /kaggle/working/checkpoints 에 저장하고 정상 종료.
     다음 세션에서는 이전 버전의 출력(체크포인트)을 입력으로 붙이고 다시 실행하면 이어서 학습한다.

3) rl / rl_eval (GPU 세션, 게임 강화학습 — 언어 모델 데이터 불필요)
     rl      : --rl_model memory | baseline | both.  /kaggle/input 의 같은 모델 체크포인트 중 update 가
               가장 큰 것에서 이어서 학습하고 /kaggle/working/rl/<모델>/ckpt.pt 에 저장한다.
               both 는 GPU 가 2 개(T4 x2)면 두 모델을 GPU 하나씩 동시에, 아니면 시간을 반씩 나눠 차례로 학습.
     rl_eval : 학습된 모델을 메인 파라미터 고정, 기억 신경망만 갱신하며 평가 (기억 기록 끔 결과도 함께).

예) python kaggle/run.py --stage data --num_docs 1500000
    python kaggle/run.py --stage train
    python kaggle/run.py --stage sample --prompt "신경 가소성이란"
    python kaggle/run.py --stage rl --rl_model both
    python kaggle/run.py --stage rl_eval --rl_model both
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
DATA_OUT = os.path.join(WORK, "esiak_data")          # data 단계 출력 (→ Kaggle Dataset)
CKPT_DIR = os.path.join(WORK, "checkpoints", "base")  # train 단계 출력
TOKENIZER_NAME = "esiak_bpe32k"


def run(cmd: list[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=REPO)


def py(script: str, *args: str) -> None:
    run([sys.executable, os.path.join(REPO, script), *args])


def find_one(pattern: str, what: str) -> str:
    hits = sorted(glob.glob(os.path.join(INPUT, "**", pattern), recursive=True))
    if not hits:
        raise SystemExit(f"[kaggle] {what} 를 /kaggle/input 에서 찾지 못했습니다. 노트북 오른쪽 'Add Input' 으로 "
                         f"data 단계 출력 데이터셋을 붙였는지 확인하세요. (찾은 패턴: {pattern})")
    if len(hits) > 1:
        print(f"[kaggle] {what} 후보가 여러 개입니다. 첫 번째를 사용: {hits}")
    return hits[0]


def checkpoint_step(path: str) -> int:
    import torch

    try:
        return int(torch.load(path, map_location="cpu", weights_only=False, mmap=True).get("step", -1))
    except Exception as e:  # 손상된 체크포인트는 건너뜀
        print(f"[kaggle] 체크포인트를 읽지 못해 건너뜀: {path} ({e})")
        return -1


def stage_data(args) -> None:
    os.makedirs(DATA_OUT, exist_ok=True)
    corpus = os.path.join(WORK, "tmp_corpus", "corpus.jsonl")  # 크기가 커서 출력에는 남기지 않는다
    lines = os.path.join(WORK, "tmp_corpus", "tokenizer_lines.txt")
    tok_prefix = os.path.join(DATA_OUT, "tokenizer", TOKENIZER_NAME)
    py("scripts/download_corpus.py", "--out", corpus, "--num_docs", str(args.num_docs),
       "--ko_ratio", str(args.ko_ratio))
    py("scripts/train_tokenizer.py", "--corpus", corpus, "--out", tok_prefix, "--lines_file", lines,
       "--max_docs", str(args.num_docs), "--vocab_size", str(args.vocab_size))
    py("scripts/prepare_data.py", "--corpus", corpus, "--tokenizer", tok_prefix + ".model",
       "--out_dir", os.path.join(DATA_OUT, "tokens"), "--val_tokens", str(args.val_tokens))
    if not args.keep_corpus:  # Kaggle 출력 용량(20GB) 절약
        shutil.rmtree(os.path.dirname(corpus), ignore_errors=True)
    print(f"[kaggle] data 단계 완료 → {DATA_OUT}\n"
          "  이 버전의 Output 에서 'New Dataset' 을 만들고, 학습 노트북에 Add Input 으로 붙이세요.")


def stage_train(args) -> None:
    meta = find_one("tokens/meta.json", "토큰 샤드(tokens/meta.json)")
    data_dir = os.path.dirname(meta)
    tokenizer = find_one(f"{TOKENIZER_NAME}.model", "토크나이저")

    # 이어서 학습: 입력으로 붙은 체크포인트 중 step 이 가장 큰 것을 작업 폴더로 복사
    os.makedirs(CKPT_DIR, exist_ok=True)
    local = os.path.join(CKPT_DIR, "ckpt.pt")
    candidates = glob.glob(os.path.join(INPUT, "**", "ckpt.pt"), recursive=True)
    if os.path.exists(local):
        candidates.append(local)
    if candidates and not args.fresh:
        best = max(candidates, key=checkpoint_step)
        print(f"[kaggle] 이어서 학습할 체크포인트: {best} (step {checkpoint_step(best)})")
        if best != local:
            shutil.copy2(best, local)
            src_best = os.path.join(os.path.dirname(best), "best.pt")
            if os.path.exists(src_best):
                shutil.copy2(src_best, os.path.join(CKPT_DIR, "best.pt"))
    else:
        print("[kaggle] 체크포인트 없음 → 처음부터 학습")

    extra = ["--resume", "false"] if args.fresh else []
    py("train.py", "--config", args.config, "--data_dir", data_dir, "--tokenizer_path", tokenizer,
       "--out_dir", CKPT_DIR, "--time_limit_hours", str(args.hours), *extra, *args.train_args)


def stage_sample(args) -> None:
    ckpt = os.path.join(CKPT_DIR, "best.pt")
    if not os.path.exists(ckpt):
        ckpt = find_one("best.pt", "체크포인트(best.pt)")
    tokenizer = find_one(f"{TOKENIZER_NAME}.model", "토크나이저")
    py("scripts/generate.py", "--ckpt", ckpt, "--tokenizer", tokenizer, "--prompt", args.prompt,
       "--num_samples", "3")


# ---------------------------------------------------------------------- 게임 강화학습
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
    ap.add_argument("--stage", choices=["data", "train", "sample", "rl", "rl_eval"], required=True)
    ap.add_argument("--num_docs", type=int, default=1_500_000)
    ap.add_argument("--ko_ratio", type=float, default=0.6)
    ap.add_argument("--vocab_size", type=int, default=32000)
    ap.add_argument("--val_tokens", type=float, default=5e6)
    ap.add_argument("--keep_corpus", action="store_true")
    ap.add_argument("--config", default="configs/kaggle.json")
    ap.add_argument("--hours", type=float, default=11.0, help="학습 시간 제한 (Kaggle 세션은 최대 12시간)")
    ap.add_argument("--fresh", action="store_true", help="체크포인트를 무시하고 처음부터 학습")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--rl_model", choices=["memory", "baseline", "both"], default="both")
    ap.add_argument("--rl_config", default="configs/rl_gpu.json")
    ap.add_argument("--eval_sessions", type=int, default=300)
    args, rest = ap.parse_known_args()
    args.train_args = rest  # 나머지 인자는 train.py / train_rl.py / eval_rl.py 로 전달
    {"data": stage_data, "train": stage_train, "sample": stage_sample,
     "rl": stage_rl, "rl_eval": stage_rl_eval}[args.stage](args)


if __name__ == "__main__":
    main()
