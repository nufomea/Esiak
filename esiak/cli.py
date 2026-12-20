"""대화형 명령줄 (Pydroid 등 휴대폰 파이썬용).  저장소 맨 위의 main.py 또는 `python -m esiak.cli`.

명령어를 한 줄씩 입력받아 실행한다.  실행 파일 옆 esiak_runs/<memory|baseline>/ 에 체크포인트·결과를 저장한다.
"""
from __future__ import annotations

import json
import math
import os
import shlex
import sys

import torch

from .rl.ppo import apply_stage, evaluate, train
from .rl.config import RLConfig, apply_env_overrides, cpu_config, parse_rl_config
from .rl.model import GameModel
from .rl.video import make_video, summary_lines

MODELS = ("memory", "baseline")
FLAGS = {"nomem", "greedy", "real", "current", "final", "fresh"}

HELP = """명령어 (괄호 [] 는 생략 가능, 모델은 memory 또는 baseline, 기본 memory)

  train [모델] [시간] [이름=값 ...]   학습. 예) train memory 2      (2시간, 기본 1시간)
                                     예) train baseline 0.5 n_envs=8
                                     체크포인트가 있으면 이어서 학습, fresh 를 붙이면 처음부터.
                                     학습 중 정지(Ctrl+C / 정지 버튼)하면 저장 후 멈춤.
  eval [모델] [세션수] [nomem] [greedy] [current] [이름=값 ...]
                                     평가: 메인 파라미터 고정, 기억만 갱신. 예) eval memory 100
                                     nomem = 기억 기록 끔, current = 학습 중 커리큘럼 단계로 (기본: 최종 단계)
  video [모델] [sessions=1] [fps=8] [skip=0] [real] [final] [seed=0] [이름=값 ...]
                                     플레이 영상(GIF). 연속한 세션 여러 개를 한 영상으로 (끝에 요약 화면).
                                     예) video memory sessions=5 fps=2
                                     real = 실전만, skip = 건너뛸 세션 수, final = 최종 단계 (기본: 학습 중 단계)
  status [모델]                      학습 기록 요약 (업데이트, 커리큘럼 단계, 최근 클리어율)
                                     학습 곡선 그래프는 저장 폴더의 train_curves.png (저장할 때마다 갱신)
  where                              저장 폴더 위치 (Kaggle 체크포인트를 쓰려면 ckpt.pt 를 여기에 복사)
  help                               이 도움말
  exit                               종료

이름=값 은 설정 덮어쓰기입니다. 예) games=pong  rule_prob=0  goal_level=0  real_frames=300
"""


def runs_dir() -> str:
    main = sys.modules.get("__main__")
    base = os.path.dirname(os.path.abspath(getattr(main, "__file__", None) or os.getcwd()))
    return os.path.join(base, "esiak_runs")


def model_dir(name: str) -> str:
    return os.path.join(runs_dir(), name)


def parse_tokens(tokens: list[str]):
    pos, kv, flags = [], {}, set()
    for t in tokens:
        if "=" in t:
            k, v = t.split("=", 1)
            kv[k.strip().lstrip("-")] = v.strip()
        elif t.lower() in FLAGS:
            flags.add(t.lower())
        else:
            pos.append(t)
    name = "memory"
    if pos and pos[0].lower() in MODELS:
        name = pos.pop(0).lower()
    return name, pos, kv, flags


def load_ckpt(name: str):
    path = os.path.join(model_dir(name), "ckpt.pt")
    if not os.path.exists(path):
        raise SystemExit(f"체크포인트가 없습니다: {path}\n  먼저 'train {name}' 을 실행하거나 ckpt.pt 를 이 위치에 복사하세요.")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = RLConfig.from_dict(ck["config"])
    cfg.train.device = "cpu"
    if cfg.train.dtype == "auto":
        cfg.train.dtype = "float32"
    model = GameModel(cfg.model, cfg.vision)
    model.load_state_dict(ck["model"])
    for p in model.parameters():
        p.requires_grad_(False)
    return path, ck, cfg, model


def env_overrides(kv: dict) -> list[str]:
    return [t for k, v in kv.items() for t in (f"--{k}", v)]


# ---------------------------------------------------------------------------------------------- 명령
def cmd_train(tokens):
    name, pos, kv, flags = parse_tokens(tokens)
    hours = float(pos[0]) if pos else 1.0
    out = model_dir(name)
    saved = os.path.join(out, "config.json")
    base = RLConfig.load(saved) if os.path.exists(saved) and "fresh" not in flags else cpu_config()
    argv = env_overrides(kv) + ["--out_dir", out, "--time_limit_hours", str(hours), "--device", "cpu",
                                "--use_memory", "true" if name == "memory" else "false"]
    if "fresh" in flags:
        argv += ["--resume", "false"]
    cfg, args = parse_rl_config(argv, base=base)
    if args.rest:
        raise SystemExit(f"알 수 없는 설정: {args.rest}")
    print(f"[train] {name} | {hours} 시간 | 저장: {out}")
    train(cfg)


def cmd_eval(tokens):
    name, pos, kv, flags = parse_tokens(tokens)
    sessions = int(pos[0]) if pos else 100
    path, ck, cfg, model = load_ckpt(name)
    print(f"[env] {apply_stage(cfg, ck, 'current' if 'current' in flags else 'final')}")
    apply_env_overrides(cfg, env_overrides(kv))
    n_envs = min(16, sessions)
    print(f"[eval] {name} update {ck.get('update')} | {sessions} 세션 ... (시간이 걸립니다)")
    res = evaluate(model, cfg, sessions, n_envs, seed=12345, device="cpu",
                   memory_writes="nomem" not in flags, greedy="greedy" in flags)
    print_summary(res, cfg.env.games)
    tag = ("_nomem" if "nomem" in flags else "") + ("_greedy" if "greedy" in flags else "")
    out = os.path.join(model_dir(name), f"eval{tag}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"저장: {out}")


def cmd_video(tokens):
    name, pos, kv, flags = parse_tokens(tokens)
    fps = float(kv.pop("fps", 8))
    sessions = int(kv.pop("sessions", 1))
    skip = int(kv.pop("skip", 0))
    seed = int(kv.pop("seed", 0))
    scale = int(kv.pop("scale", 4))
    path, ck, cfg, model = load_ckpt(name)
    print(f"[env] {apply_stage(cfg, ck, 'final' if 'final' in flags else 'current')}")
    apply_env_overrides(cfg, env_overrides(kv))
    n = 1
    while os.path.exists(os.path.join(model_dir(name), f"play_{n}.gif")):
        n += 1
    out = os.path.join(model_dir(name), f"play_{n}.gif")
    print(f"[video] {name} 세션 {sessions} 개 녹화 중 ... (세션당 수십 초~몇 분)")
    frames, records = make_video(model, cfg, "cpu", out, sessions=sessions, fps=fps, seed=seed, skip_sessions=skip,
                                 greedy="greedy" in flags, real_only="real" in flags,
                                 memory_writes="nomem" not in flags, scale=scale)
    for line in summary_lines(records):
        print("  " + line)
    print(f"저장: {out}  ({frames} 프레임, {fps} fps → 약 {frames / fps:.0f}초)")


def fmt(x, spec=".2f"):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def print_summary(s: dict, games) -> None:
    if not s:
        print("  (기록된 세션 없음)")
        return
    print(f"  클리어율 {fmt(s.get('clear_rate'))} | 평균 클리어 프레임(실전) {fmt(s.get('clear_time'), '.0f')} "
          f"| 평균 실패 {fmt(s.get('fails'), '.1f')}회")
    for g in games:
        if f"{g}/n" in s:
            print(f"    {g:6s} 클리어율 {fmt(s.get(g + '/clear_rate'))}  클리어 시간 {fmt(s.get(g + '/clear_time'), '.0f')}"
                  f"  ({s[g + '/n']} 세션)")


def cmd_status(tokens):
    names = [t.lower() for t in tokens if t.lower() in MODELS] or list(MODELS)
    for name in names:
        path = os.path.join(model_dir(name), "ckpt.pt")
        if not os.path.exists(path):
            print(f"[{name}] 체크포인트 없음 ({path})")
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        hist = ck.get("history", [])
        last = hist[-1] if hist else {}
        print(f"[{name}] update {ck.get('update')} | 프레임 {last.get('frames', 0) / 1e6:.2f}M "
              f"| 세션 {last.get('sessions', 0)} | 커리큘럼 단계 {ck.get('curriculum_stage', 0) + 1} "
              f"(클리어 조건 {last.get('goal_level', '-')}, 규칙 {fmt(last.get('rule_prob'))}) "
              f"| {fmt(last.get('fps'), '.0f')} fps")
        print_summary(last, RLConfig.from_dict(ck["config"]).env.games)
        if len(hist) > 1:
            print("  최근 기록 (update: 클리어율 / 클리어 시간):")
            for r in hist[-6:]:
                print(f"    {r['update']:7d}: {fmt(r.get('clear_rate'))} / {fmt(r.get('clear_time'), '.0f')}"
                      f"  단계 {r.get('stage', 0) + 1}  ent {fmt(r.get('entropy'))}")


def cmd_where(tokens):
    print(f"저장 폴더: {runs_dir()}")
    for n in MODELS:
        print(f"  {n:8s}: {model_dir(n)}  (ckpt.pt {'있음' if os.path.exists(os.path.join(model_dir(n), 'ckpt.pt')) else '없음'})")


COMMANDS = {"train": cmd_train, "eval": cmd_eval, "video": cmd_video, "status": cmd_status, "where": cmd_where,
            "help": lambda t: print(HELP)}


def run_line(line: str) -> bool:
    """한 줄 실행. 종료 명령이면 False."""
    try:
        tokens = shlex.split(line)
    except ValueError as e:
        print(f"입력 오류: {e}")
        return True
    if not tokens:
        return True
    cmd = tokens[0].lower()
    if cmd in ("exit", "quit", "q"):
        return False
    fn = COMMANDS.get(cmd)
    if fn is None:
        print(f"알 수 없는 명령어: {cmd}  ('help' 로 목록 보기)")
        return True
    try:
        fn(tokens[1:])
    except SystemExit as e:
        print(e)
    except KeyboardInterrupt:
        print("\n[중단됨]")
    except Exception as e:  # 대화형: 오류가 나도 계속
        print(f"오류: {type(e).__name__}: {e}")
    return True


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv:  # 명령줄 인자로 한 번만 실행
        run_line(shlex.join(argv))
        return
    print(f"Esiak — 기억 신경망 게임 강화학습 (torch {torch.__version__}, CPU 스레드 {torch.get_num_threads()})")
    print("'help' 로 명령어 보기, 'exit' 로 종료.")
    while True:
        try:
            line = input("\nesiak> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not run_line(line):
            break


if __name__ == "__main__":
    main()
