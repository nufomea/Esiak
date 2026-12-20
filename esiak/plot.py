"""PIL 만으로 그리는 간단한 꺾은선 그래프 (matplotlib 없이 휴대폰·Kaggle 어디서나)."""
from __future__ import annotations

import math

from PIL import Image, ImageDraw

COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75),
          (227, 119, 194), (127, 127, 127)]


def line_plot(series: dict[str, list[tuple[float, float]]], path: str, title: str = "", xlabel: str = "",
              size: tuple[int, int] = (900, 520)) -> None:
    W, H = size
    L, R, T, B = 70, 220, 40, 50
    pts = [(x, y) for s in series.values() for x, y in s if y is not None and math.isfinite(y)]
    img = Image.new("RGB", size, "white")
    g = ImageDraw.Draw(img)
    g.text((L, 12), title, fill="black")
    if not pts:
        img.save(path)
        return
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    if x1 == x0:
        x1 = x0 + 1
    pad = (y1 - y0) * 0.05 or 0.1
    y0, y1 = y0 - pad, y1 + pad
    X = lambda x: L + (x - x0) / (x1 - x0) * (W - L - R)
    Y = lambda y: H - B - (y - y0) / (y1 - y0) * (H - T - B)
    g.rectangle([L, T, W - R, H - B], outline=(180, 180, 180))
    for i in range(6):
        yv = y0 + (y1 - y0) * i / 5
        g.line([L, Y(yv), W - R, Y(yv)], fill=(235, 235, 235))
        g.text((5, Y(yv) - 6), f"{yv:.3f}", fill="black")
        xv = x0 + (x1 - x0) * i / 5
        g.text((X(xv) - 15, H - B + 8), f"{xv:g}", fill="black")
    g.text(((W - R + L) // 2 - 20, H - 20), xlabel, fill="black")
    for i, (name, s) in enumerate(series.items()):
        c = COLORS[i % len(COLORS)]
        s = [(x, y) for x, y in s if y is not None and math.isfinite(y)]
        if len(s) > 1:
            g.line([(X(x), Y(y)) for x, y in s], fill=c, width=2)
        for x, y in s:
            g.ellipse([X(x) - 2, Y(y) - 2, X(x) + 2, Y(y) + 2], fill=c)
        g.rectangle([W - R + 15, T + 20 * i + 4, W - R + 30, T + 20 * i + 14], fill=c)
        g.text((W - R + 36, T + 20 * i + 3), name, fill="black")
    img.save(path)
