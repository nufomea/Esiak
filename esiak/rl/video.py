"""한 세션의 플레이를 GIF 영상으로 만든다 (모델이 실제로 어떻게 행동하는지 보기 위한 시각화).

검은 화면 → 연습(교과서/시험 플레이) → 실전 → 종료까지 모델의 결정(연습 스킵, 교과서↔테스트 전환 포함)을 그대로 녹화한다.
각 영상 프레임 = [모델이 본 화면 | 모델이 예측한 다음 화면] + 아래 정보 줄
  (게임, 단계, 목표 진행, 누른 키 → 실제 실행된 키, 보상, 누적 보상, 실패 횟수, 규칙).
반투명(연습) 화면은 체크무늬 위에 겹쳐 그려 투명도가 보이게 한다.
기억 모델이면 평가와 똑같이 기억 신경망만 온라인으로 갱신하며 플레이한다.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import GifImagePlugin, Image, ImageDraw, ImageFont

from ..games.base import CHANGE, DECIDE, N_ACTIONS
from ..games.session import DEFAULT_PALETTE
from .a2c import Runner, autocast_ctx, resolve_dtype
from .config import RLConfig
from .model import GameModel

N_LINES = 5  # 정보 줄 수
MIN_WIDTH = 760  # 가장 긴 규칙 줄이 들어가는 폭
KEYS_EN = ["none", "up", "down", "left", "right", "DECIDE", "CHANGE"]
assert len(KEYS_EN) == N_ACTIONS


def describe_rules_en(rules) -> str:
    parts = []
    if rules.in_flip_ud: parts.append("screen-flipUD")
    if rules.in_flip_lr: parts.append("screen-flipLR")
    if rules.in_rot90: parts.append(f"screen-rot{rules.in_rot90 * 90}")
    m = rules.key_matrix
    if not np.array_equal(m, np.eye(2, dtype=int)):
        names = {(-1, 0): "up", (1, 0): "down", (0, -1): "left", (0, 1): "right"}
        mapping = [f"{k}->{names[tuple(int(v) for v in m @ np.array(d))]}"
                   for d, k in [((-1, 0), "up"), ((0, -1), "left")]]
        parts.append("keys(" + ",".join(mapping) + ")")
    if not np.allclose(rules.palette, DEFAULT_PALETTE): parts.append("colors")
    parts += [f"+{f}" for f, on in rules.features.items() if on]
    return " ".join(parts) or "default rules"


def _checker(size: int, cell: int = 8) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size]
    return np.where(((y // cell) + (x // cell)) % 2 == 0, 0.30, 0.42).astype(np.float32)[..., None]


def _to_rgb(frame: np.ndarray, scale: int) -> Image.Image:
    """(4, 64, 64) RGBA [0,1] → 확대한 RGB 이미지 (알파는 체크무늬 위에 합성)."""
    rgb, a = frame[:3].transpose(1, 2, 0), frame[3][..., None]
    out = rgb * a + _checker(rgb.shape[0], 4) * (1 - a)
    img = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
    return img.resize((img.width * scale, img.height * scale), Image.NEAREST)


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # 구버전 Pillow
        return ImageFont.load_default()


def compose(screen: np.ndarray, pred: np.ndarray | None, lines: list[str], scale: int, font) -> Image.Image:
    left = _to_rgb(screen, scale)
    w, h = left.size
    gap, line_h = 8, font.size + 6 if hasattr(font, "size") else 16
    lines = (lines + [""] * N_LINES)[:N_LINES]  # 모든 프레임의 크기를 같게
    width = max(2 * w + gap, MIN_WIDTH)  # 고정 폭 (프레임마다 크기가 다르면 GIF 가 잘린다)
    img = Image.new("RGB", (width, h + 22 + line_h * N_LINES + 6), (20, 20, 24))
    d = ImageDraw.Draw(img)
    d.text((4, 3), "screen (model input)", fill=(200, 200, 200), font=font)
    d.text((w + gap + 4, 3), "model's predicted next screen", fill=(200, 200, 200), font=font)
    img.paste(left, (0, 22))
    if pred is not None:
        img.paste(_to_rgb(pred, scale), (w + gap, 22))
    for i, line in enumerate(lines):
        d.text((6, h + 26 + i * line_h), line, fill=(235, 235, 235), font=font)
    return img


def _fixed_palette() -> Image.Image:
    """모든 프레임이 함께 쓰는 고정 256 색 팔레트 (6x7x6 색 + 회색 4). 프레임마다 색이 흔들리지 않고 빠르다."""
    cols = [(r * 51, g * 42, b * 51) for r in range(6) for g in range(7) for b in range(6)]
    cols += [(64, 64, 64), (96, 96, 96), (160, 160, 160), (224, 224, 224)]
    pal = Image.new("P", (1, 1))
    pal.putpalette([c for rgb in cols for c in rgb])
    return pal


class GifWriter:
    """프레임을 받는 즉시 파일에 쓰는 GIF 기록기 (긴 영상도 메모리를 거의 쓰지 않는다)."""

    def __init__(self, path: str, fps: float = 8.0):
        self.f = open(path, "wb")
        self.duration = max(20, int(round(1000 / fps)))
        self.palette = _fixed_palette()
        self.pending: Image.Image | None = None   # 마지막 프레임을 더 오래 보여주려고 한 장 늦게 쓴다
        self.count = 0

    def _write(self, img: Image.Image, duration: int) -> None:
        p = img.convert("RGB").quantize(palette=self.palette, dither=Image.Dither.NONE)
        if self.count == 0:
            header, _ = GifImagePlugin.getheader(p, info={"loop": 0})
            self.f.write(b"".join(header))
        for chunk in GifImagePlugin.getdata(p, duration=duration):
            self.f.write(chunk)
        self.count += 1

    def add(self, img: Image.Image) -> None:
        if self.pending is not None:
            self._write(self.pending, self.duration)
        self.pending = img

    def close(self, hold_end: float = 2.0) -> int:
        if self.pending is not None:
            self._write(self.pending, max(self.duration, int(hold_end * 1000)))
            self.pending = None
        self.f.write(b";")
        self.f.close()
        if self.count == 0:
            raise ValueError("저장할 프레임이 없습니다")
        return self.count


@torch.no_grad()
def iter_play_frames(model: GameModel, cfg: RLConfig, device: str, sessions: int = 1, seed: int = 0,
                     skip_sessions: int = 0, greedy: bool = False, real_only: bool = False,
                     memory_writes: bool = True, scale: int = 4, max_frames: int = 5000):
    """연속한 세션들을 플레이하며 영상 프레임을 하나씩 내보낸다: (이미지, 세션 기록 또는 None).
    세션 기록은 그 세션이 끝나는 프레임에 함께 나온다.  기억은 세션마다 평소처럼 초기화된다."""
    dtype = resolve_dtype(cfg.train.dtype, device)
    model.eval()
    runner = Runner(model, cfg, device, autocast_ctx(dtype, device), 1, seed=seed, memory_writes=memory_writes)
    env = runner.env.envs[0]
    done = 0
    while done < skip_sessions:  # 앞 세션들은 건너뛴다 (다른 게임·규칙을 보고 싶을 때)
        action, _, _, _ = runner.act(grad=False, greedy=greedy)
        done += len(runner.step_env(action)[3])
    font = _font(14)
    for k in range(sessions):
        tag = f"[session {k + 1}/{sessions}] " if sessions > 1 else ""
        total_reward = 0.0
        for _ in range(max_frames):
            phase = env.phase
            screen = runner.frames[0, -1].float().cpu().numpy()
            action, _, _, patch_h = runner.act(grad=False, greedy=greedy)
            info = None
            if env.game is not None and phase != "black":
                mode = f" ({env.mode})" if phase == "practice" else ""
                info = (f"{tag}{env.game.name}  {phase}{mode}  goal {env.game.progress}/{env.game.goal}  "
                        f"practice {env.practice_t}/{cfg.env.practice_frames}  real {env.real_t}/{cfg.env.real_frames}")
                rules = describe_rules_en(env.rules)
            reward, executed, _, recs = runner.step_env(action)
            total_reward += float(reward[0])
            in_real = phase == "real" or (phase == "white" and env.after_white == "real")
            if not real_only or in_real or recs:
                with runner.ctx:
                    pred = model.predict_next(patch_h, executed)[0].float().cpu().numpy()
                key, exe = KEYS_EN[int(action[0])], KEYS_EN[int(executed[0])]
                lines = [info or (f"{tag}BLACK: new session" if phase == "black" else tag + phase),
                         f"pressed {key:6s} -> executed {exe:6s}  reward {float(reward[0]):+.3f}  "
                         f"total {total_reward:+.2f}  fails {env.fails if env.game else 0}",
                         ("rules: " + rules) if info else "", "", ""]
                if phase == "practice" and int(action[0]) == DECIDE:
                    lines[3] = f">> SKIP: model pressed DECIDE after {env.practice_t} practice frames -> real play"
                elif phase == "practice" and int(action[0]) == CHANGE:
                    lines[3] = f">> CHANGE: practice mode switched to {env.mode} at practice frame {env.practice_t}"
                if recs:
                    r = recs[0]
                    lines[4] = (("CLEAR" if r["cleared"] else "FAILED (time limit)")
                                + f"  time {r['clear_time'] if r['cleared'] else '-'} frames"
                                + f" (practice {r['practice_frames']}, real {r['real_frames']})")
                yield compose(screen, pred, lines, scale, font), (dict(recs[0], rules_en=rules) if recs else None)
            if recs:
                break


def summary_lines(records: list[dict]) -> list[str]:
    n = len(records)
    cleared = [r for r in records if r["cleared"]]
    lines = [f"SUMMARY: {n} sessions, cleared {len(cleared)}/{n}"
             + (f", mean clear time {np.mean([r['clear_time'] for r in cleared]):.0f} frames" if cleared else "")]
    for i, r in enumerate(records):
        res = f"CLEAR {r['clear_time']:4d}" if r["cleared"] else "FAIL  ----"
        lines.append(f"{i + 1:3d}. {r['game']:6s} {res}  (practice {r['practice_frames']:3d}{' skip' if r['skipped'] else '     '}"
                     f" demo {r.get('demo_frames', 0):3d} chg {r.get('mode_changes', 0)}, "
                     f"real {r['real_frames']:3d}, fails {r['fails']})  {r.get('rules_en', '')}")
    return lines


def summary_frame(records: list[dict], size: tuple[int, int]) -> Image.Image:
    """마지막에 붙는 요약 화면 (세션별 게임·결과·클리어 시간)."""
    font = _font(14)
    img = Image.new("RGB", size, (20, 20, 24))
    d = ImageDraw.Draw(img)
    lines = summary_lines(records)
    line_h = 20
    max_lines = max(1, (size[1] - 10) // line_h)
    if len(lines) > max_lines:
        lines = lines[:max_lines - 1] + [f"... ({len(lines) - max_lines + 1} more)"]
    for i, line in enumerate(lines):
        d.text((8, 6 + i * line_h), line, fill=(235, 235, 235), font=font)
    return img


def make_video(model: GameModel, cfg: RLConfig, device: str, path: str, sessions: int = 1, fps: float = 8.0,
               hold_end: float = 2.0, **kw) -> tuple[int, list[dict]]:
    """연속한 sessions 개 세션을 한 GIF 로 저장하고 (프레임 수, 세션 기록들) 을 돌려준다.
    sessions > 1 이면 끝에 세션별 결과 요약 화면을 붙인다."""
    writer = GifWriter(path, fps)
    records: list[dict] = []
    size = None
    try:
        for img, rec in iter_play_frames(model, cfg, device, sessions=sessions, **kw):
            size = img.size
            writer.add(img)
            if rec is not None:
                records.append(rec)
        if sessions > 1 and size is not None:
            writer.add(summary_frame(records, size))
            hold_end = max(hold_end, 5.0)
    except BaseException:  # 중단돼도 파일은 닫는다
        writer.f.close()
        raise
    return writer.close(hold_end), records
