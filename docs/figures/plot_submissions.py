"""Draw docs/figures/submissions.svg from docs/figures/submissions.csv.

Standard library only:  python docs/figures/plot_submissions.py
Failed runs (score 0.00) and uploaded files of unknown origin are left out of the plot.
"""
from __future__ import annotations

import csv
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS = [("franzen", "Franzen's notebook, rerun", "#f47230"),
        ("ours", "Our harness versions", "#257de0")]
X_MIN, X_MAX = 14.0, 36.0
WIDTH, LEFT, RIGHT = 760, 210, 30
TOP, ROW_H = 64, 74
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def x_of(score: float) -> float:
    return LEFT + (score - X_MIN) / (X_MAX - X_MIN) * (WIDTH - LEFT - RIGHT)


def main() -> None:
    with open(HERE / "submissions.csv", newline="", encoding="utf-8") as handle:
        records = [r for r in csv.DictReader(handle) if float(r["private"]) > 0 and r["source"] != "unknown"]
    height = TOP + ROW_H * len(ROWS) + 56
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
           f'font-family="Helvetica, Arial, sans-serif" font-size="13">',
           f'<rect width="{WIDTH}" height="{height}" fill="#ffffff"/>',
           f'<text x="{LEFT}" y="26" font-size="15" font-weight="bold" fill="{TEXT}">'
           'Private leaderboard score of each hidden-set submission</text>',
           f'<text x="{LEFT}" y="46" fill="{MUTED}">One dot per submission; the bar marks the mean. '
           'Failed runs are left out.</text>']
    axis_y = TOP + ROW_H * len(ROWS)
    for tick in range(int(X_MIN) + 1, int(X_MAX) + 1, 5):
        x = x_of(tick)
        out.append(f'<line x1="{x:.1f}" y1="{TOP}" x2="{x:.1f}" y2="{axis_y}" stroke="{GRID}"/>')
        out.append(f'<text x="{x:.1f}" y="{axis_y + 18}" text-anchor="middle" fill="{MUTED}">{tick}</text>')
    out.append(f'<text x="{(LEFT + WIDTH - RIGHT) / 2:.1f}" y="{axis_y + 40}" text-anchor="middle" '
               f'fill="{MUTED}">Private score (about half of the 110 hidden games)</text>')
    for index, (source, label, color) in enumerate(ROWS):
        cy = TOP + ROW_H * index + ROW_H / 2
        scores = [float(r["private"]) for r in records if r["source"] == source]
        mean = statistics.mean(scores)
        out.append(f'<text x="{LEFT - 14}" y="{cy - 4:.1f}" text-anchor="end" fill="{TEXT}">{label}</text>')
        out.append(f'<text x="{LEFT - 14}" y="{cy + 13:.1f}" text-anchor="end" fill="{MUTED}">'
                   f'n = {len(scores)}, mean {mean:.1f}</text>')
        for record in records:
            if record["source"] != source:
                continue
            x = x_of(float(record["private"]))
            out.append(f'<circle cx="{x:.1f}" cy="{cy:.1f}" r="5.5" fill="{color}" fill-opacity="0.8" '
                       'stroke="#ffffff" stroke-width="2"/>')
            if "r18" in record["notebook"]:
                out.append(f'<text x="{x:.1f}" y="{cy + 24:.1f}" text-anchor="middle" fill="{MUTED}">r18</text>')
            if record["selected"] == "yes":
                out.append(f'<circle cx="{x:.1f}" cy="{cy:.1f}" r="10" fill="none" stroke="{TEXT}" stroke-width="1.5"/>')
                tag = "final score" if record["note"] == "final score" else "selected"
                out.append(f'<text x="{x:.1f}" y="{cy - 16:.1f}" text-anchor="middle" fill="{TEXT}">'
                           f'{tag} {float(record["private"]):.2f}</text>')
        mx = x_of(mean)
        out.append(f'<line x1="{mx:.1f}" y1="{cy - 14:.1f}" x2="{mx:.1f}" y2="{cy + 14:.1f}" '
                   f'stroke="{TEXT}" stroke-width="2" stroke-linecap="round"/>')
    out.append("</svg>")
    (HERE / "submissions.svg").write_text("\n".join(out) + "\n", encoding="utf-8")
    for source, label, _ in ROWS:
        scores = [float(r["private"]) for r in records if r["source"] == source]
        print(f"{label}: n={len(scores)} mean={statistics.mean(scores):.2f} "
              f"sd={statistics.stdev(scores):.2f} min={min(scores):.2f} max={max(scores):.2f}")


if __name__ == "__main__":
    main()
