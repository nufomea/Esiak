"""학습 곡선 그래프 (PIL 만 사용: matplotlib 없는 환경(Pydroid, Kaggle 최소 이미지)에서도 그린다).

가로축은 세션 수.  모든 값을 10 세션(bin)씩 묶어 평균한다.
  * 로스: 업데이트마다 기록한 값을, 그 업데이트가 끝났을 때의 세션 수가 속한 묶음에 넣어 평균
  * 클리어율: 묶음 안 세션의 클리어 비율
  * 클리어 프레임: 묶음 안 클리어한 세션의 평균 실전 프레임 (클리어가 없으면 비움)
옅은 선 = 묶음 값, 진한 선 = 이동 평균.  세로 점선 = 커리큘럼 단계가 오른 지점.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BIN = 10
SURFACE, TEXT, TEXT2, GRID = (255, 255, 255), (25, 25, 25), (102, 102, 102), (232, 232, 232)
SERIES = [(0x25, 0x7d, 0xe0), (0xf4, 0x72, 0x30), (0x00, 0xb8, 0x94)]   # 파랑, 주황, 청록
SERIES_LIGHT = [(0x9d, 0xc8, 0xf7), (0xf9, 0xc4, 0xa6), (0x99, 0xe3, 0xd4)]


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def bin_sessions(session_log: list) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int]]:
    """세션 기록 → (묶음 가로 위치, 클리어율, 클리어 프레임, 단계가 오른 세션 위치)."""
    n = len(session_log) // BIN
    xs, rate, frames = [], [], []
    for b in range(n):
        chunk = session_log[b * BIN:(b + 1) * BIN]
        xs.append((b + 1) * BIN)
        rate.append(np.mean([c[0] for c in chunk]))
        t = [c[1] for c in chunk if c[0]]
        frames.append(np.mean(t) if t else np.nan)
    stages = [i for i in range(1, len(session_log)) if session_log[i][2] != session_log[i - 1][2]]
    return np.asarray(xs, float), np.asarray(rate, float), np.asarray(frames, float), stages


def bin_curve(curve: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    groups: dict[int, list[float]] = {}
    for c in curve:
        v = c.get(key)
        if v is None or not math.isfinite(v):
            continue
        groups.setdefault(c["sessions"] // BIN, []).append(v)
    ks = sorted(groups)
    return np.asarray([(k + 1) * BIN for k in ks], float), np.asarray([np.mean(groups[k]) for k in ks], float)


def moving_average(y: np.ndarray, w: int) -> np.ndarray:
    out = np.full_like(y, np.nan)
    for i in range(len(y)):
        seg = y[max(0, i - w + 1):i + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg):
            out[i] = seg.mean()
    return out


def _nice(v: float) -> str:
    a = abs(v)
    if a == 0:
        return "0"
    if a >= 100:
        return f"{v:.0f}"
    if a >= 1:
        return f"{v:.2f}".rstrip("0").rstrip(".")
    return f"{v:.3g}"


def _panel(d: ImageDraw.ImageDraw, box, title: str, series: list[tuple[str, np.ndarray, np.ndarray]],
           x_max: float, stages: list[int], font, small, y_range=None) -> None:
    x0, y0, x1, y1 = box
    d.text((x0, y0 - 22), title, fill=TEXT, font=font)
    ys = np.concatenate([s[2][np.isfinite(s[2])] for s in series]) if series else np.array([])
    if y_range is not None:
        lo, hi = y_range
    elif ys.size:
        lo, hi = np.percentile(ys, 1), np.percentile(ys, 99)  # 튀는 값에 축이 끌려가지 않게
        if hi - lo < 1e-9:
            lo, hi = lo - 0.5, hi + 0.5
        pad = (hi - lo) * 0.08
        lo, hi = lo - pad, hi + pad
    else:
        lo, hi = 0.0, 1.0
    for i in range(5):  # 옅은 눈금선 + 값
        v = lo + (hi - lo) * i / 4
        yy = y1 - (y1 - y0) * i / 4
        d.line([(x0, yy), (x1, yy)], fill=GRID, width=1)
        d.text((x0 - 6, yy), _nice(v), fill=TEXT2, font=small, anchor="rm")
    for s in stages:
        xx = x0 + (x1 - x0) * s / max(x_max, 1)
        for yy in range(int(y0), int(y1), 6):
            d.line([(xx, yy), (xx, min(yy + 3, y1))], fill=(180, 180, 180), width=1)

    def pts(xs, ys):
        out = []
        for x, y in zip(xs, ys):
            if not math.isfinite(y):
                if len(out) > 1:
                    yield out
                out = []
                continue
            y = min(max(y, lo), hi)
            out.append((x0 + (x1 - x0) * x / max(x_max, 1), y1 - (y1 - y0) * (y - lo) / (hi - lo)))
        if out:
            yield out

    w = max(3, len(series[0][1]) // 40) if series and len(series[0][1]) else 3
    for i, (_, xs, ys) in enumerate(series):
        for seg in pts(xs, ys):
            if len(seg) > 1:
                d.line(seg, fill=SERIES_LIGHT[i], width=1)
    for i, (_, xs, ys) in enumerate(series):
        for seg in pts(xs, moving_average(ys, w)):
            if len(seg) > 1:
                d.line(seg, fill=SERIES[i], width=2)
            else:
                d.ellipse([seg[0][0] - 3, seg[0][1] - 3, seg[0][0] + 3, seg[0][1] + 3], fill=SERIES[i])
    if len(series) > 1:  # 범례 (2 개 이상일 때만)
        lx = x1
        for i, (name, _, _) in reversed(list(enumerate(series))):
            tw = d.textlength(name, font=small)
            lx -= tw + 4
            d.text((lx, y0 - 18), name, fill=TEXT, font=small)
            lx -= 18
            d.line([(lx, y0 - 11), (lx + 14, y0 - 11)], fill=SERIES[i], width=3)
            lx -= 14
    d.line([(x0, y1), (x1, y1)], fill=TEXT2, width=1)


def plot_curves(curve: list[dict], session_log: list, path: str, width: int = 1100) -> None:
    """로스·클리어율·클리어 프레임 그래프를 PNG 로 저장한다."""
    font, small = _font(16), _font(12)
    xs_s, rate, frames, stages = bin_sessions(session_log)
    loss = bin_curve(curve, "loss")
    aux = bin_curve(curve, "aux")
    ms, ml = bin_curve(curve, "mem_short"), bin_curve(curve, "mem_long")
    x_max = max([len(session_log)] + [c["sessions"] for c in curve[-1:]] + [BIN])
    panels = [
        ("PPO loss (total)", [("loss", *loss)], None),
        ("next-frame prediction MSE (aux)", [("aux", *aux)], None),
        ("memory write loss (frame MSE + action CE)",
         [s for s in (("short-term", *ms), ("long-term", *ml)) if len(s[1])], None),
        (f"clear rate (per {BIN} sessions)", [("clear rate", xs_s, rate)], (0.0, 1.0)),
        ("clear frames (real-play frames, cleared sessions)", [("frames", xs_s, frames)], None),
    ]
    ph, gap, left, right, top = 170, 56, 70, 24, 40
    height = top + len(panels) * (ph + gap) + 30
    img = Image.new("RGB", (width, height), SURFACE)
    d = ImageDraw.Draw(img)
    d.text((left, 8), f"sessions {len(session_log)}, updates {curve[-1]['update'] if curve else 0}  "
                      f"(binned per {BIN} sessions; light = bin, dark = moving average; dotted = curriculum step)",
           fill=TEXT2, font=small)
    for i, (title, series, yr) in enumerate(panels):
        y0 = top + 22 + i * (ph + gap)
        _panel(d, (left, y0, width - right, y0 + ph), title, series, x_max, stages, font, small, yr)
    yb = top + 22 + len(panels) * (ph + gap) - gap + 6
    for i in range(6):
        v = x_max * i / 5
        xx = left + (width - right - left) * i / 5
        d.text((xx, yb), f"{v:.0f}", fill=TEXT2, font=small, anchor="mt")
    d.text(((left + width - right) / 2, yb + 16), "sessions", fill=TEXT2, font=small, anchor="mt")
    img.save(path)
