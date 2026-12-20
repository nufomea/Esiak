"""여러 실행(runs/*) 의 마지막 평가를 표로 비교하고 적응 곡선 그래프를 그린다.

예) python scripts/compare.py runs/memory runs/nomem runs/full --out runs/compare.png
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from esiak.plot import line_plot  # noqa: E402
from esiak.train import FLIP_BINS  # noqa: E402

COLS = ["ce_all", "acc_all", "ce_onset", "acc_onset", *[f"flip_{a}_{b}" for a, b in FLIP_BINS], "frame"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", default="")
    a = p.parse_args()
    rows, series = [], {}
    for run in a.runs:
        ev = json.load(open(os.path.join(run, "metrics.json")))["eval"][-1]
        name = os.path.basename(run.rstrip("/"))
        rows.append((name, ev))
        series[name] = [((x + y) / 2, ev[f"flip_{x}_{y}"]) for x, y in FLIP_BINS]
        if "nowrite_ce_all" in ev:
            rows.append((name + " (기록 끔)", {k: ev.get("nowrite_" + k, float("nan")) for k in COLS}))
            series[name + " no-write"] = [((x + y) / 2, ev[f"nowrite_flip_{x}_{y}"]) for x, y in FLIP_BINS]
    print("| 실행 | step | " + " | ".join(COLS) + " |")
    print("|---" * (len(COLS) + 2) + "|")
    for name, ev in rows:
        print(f"| {name} | {ev.get('step', '')} | " + " | ".join(f"{ev[c]:.4f}" for c in COLS) + " |")
    if a.out:
        line_plot(series, a.out, title="key CE after rule flip", xlabel="decisions since flip")


if __name__ == "__main__":
    main()
