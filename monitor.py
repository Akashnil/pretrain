"""Zero-dependency live training monitor & self-updating HTML dashboard generator.

Reads `runs/<run>/metrics.jsonl` and:
1. Prints a clean terminal summary (latest step, progress %, ETA, 5-genre validation BPB trend, peak VRAM).
2. Writes a standalone interactive browser dashboard (`runs/<run>/dashboard.html`) with SVG loss,
   5-genre BPB, learning-rate, and throughput charts (auto-refreshes every 15 seconds while open!).

Usage:
  python monitor.py --run-dir runs/stage1_139m_overnight_3080 --watch
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import List


def _svg_polyline(points: List[tuple[float, float]], width: int = 520, height: int = 170, color: str = "#38bdf8") -> str:
    if not points:
        return f'<svg width="{width}" height="{height}"><text x="20" y="85" fill="#94a3b8">Waiting for data...</text></svg>'
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(1e-9, max_x - min_x)
    span_y = max(1e-6, max_y - min_y)
    pad_l, pad_r, pad_t, pad_b = 48, 16, 16, 26
    w = width - pad_l - pad_r
    h = height - pad_t - pad_b

    coords = []
    for x, y in points:
        px = pad_l + ((x - min_x) / span_x) * w
        py = pad_t + h - ((y - min_y) / span_y) * h
        coords.append(f"{px:.1f},{py:.1f}")
    poly = " ".join(coords)
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}">'
        f'<rect x="{pad_l}" y="{pad_t}" width="{w}" height="{h}" fill="#0f172a" stroke="#1e293b"/>'
        f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{poly}"/>'
        f'<text x="4" y="{pad_t + 10}" fill="#94a3b8" font-size="11">{max_y:.3f}</text>'
        f'<text x="4" y="{pad_t + h}" fill="#94a3b8" font-size="11">{min_y:.3f}</text>'
        f'<text x="{pad_l}" y="{height - 6}" fill="#64748b" font-size="11">step {int(min_x)}</text>'
        f'<text x="{width - 75}" y="{height - 6}" fill="#64748b" font-size="11">step {int(max_x)}</text>'
        f"</svg>"
    )


def build_dashboard(run_dir: Path) -> str:
    metrics_path = run_dir / "metrics.jsonl"
    if not metrics_path.exists():
        return "No metrics.jsonl found yet."

    raw_events = []
    with metrics_path.open("r", encoding="utf-8") as mf:
        for line in mf:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("type") in ("train", "val") and "step" in row:
                raw_events.append(row)

    # Deduplicate overlapping restarts/resumes: whenever a new `train` event has `step <= last_train_step`,
    # trim all prior train & val events from `>= step` so only the latest active trajectory is plotted.
    clean_events = []
    last_train_step = -1
    for ev in raw_events:
        s = int(ev["step"])
        if ev["type"] == "train":
            if s <= last_train_step:
                clean_events = [prev for prev in clean_events if int(prev["step"]) < s]
            last_train_step = s
        clean_events.append(ev)

    train_rows = [r for r in clean_events if r["type"] == "train"]
    val_rows = [r for r in clean_events if r["type"] == "val"]

    if not train_rows:
        return "metrics.jsonl exists, waiting for step 1..."

    last = train_rows[-1]
    total_steps = last.get("total_steps", last["step"])
    pct = 100.0 * last["step"] / max(1, total_steps)
    eta_min = last.get("eta_sec", 0.0) / 60.0
    best_val = min((r["val_bpb_weighted"] for r in val_rows if "val_bpb_weighted" in r), default=None)

    loss_svg = _svg_polyline([(r["step"], r["loss"]) for r in train_rows], color="#38bdf8")
    bpb_svg = _svg_polyline(
        [(r["step"], r["val_bpb_weighted"]) for r in val_rows if "val_bpb_weighted" in r], color="#34d399"
    )
    lr_svg = _svg_polyline([(r["step"], r["lr"] * 1000.0) for r in train_rows], color="#fbbf24")
    tps_svg = _svg_polyline([(r["step"], r["tok_per_sec"]) for r in train_rows], color="#a78bfa")

    latest_val_html = ""
    if val_rows:
        lv = val_rows[-1]
        latest_val_html = (
            f"Weighted: <b>{lv.get('val_bpb_weighted')}</b> | Equal: <b>{lv.get('val_bpb_equal')}</b> | "
            f"Sci: {lv.get('val_bpb_science', '-')} | Code: {lv.get('val_bpb_code', '-')} | "
            f"Wiki: {lv.get('val_bpb_encyclopedia', '-')} | News: {lv.get('val_bpb_news', '-')} | "
            f"Fic: {lv.get('val_bpb_fiction', '-')}"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta http-equiv="refresh" content="15"/>
<title>PreTrain Live Monitor - {run_dir.name}</title>
<style>
  body {{ background:#020617; color:#e2e8f0; font-family:system-ui,-apple-system,sans-serif; margin:24px; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:12px; margin-bottom:18px; }}
  .card {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:14px; }}
  .label {{ color:#94a3b8; font-size:12px; text-transform:uppercase; }}
  .val {{ font-size:22px; font-weight:700; margin-top:4px; color:#f8fafc; }}
  .charts {{ display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }}
  @media (max-width: 960px) {{ .charts {{ grid-template-columns:1fr; }} }}
  .panel {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:14px; }}
  h3 {{ margin:0 0 10px 0; font-size:14px; color:#cbd5e1; }}
</style>
</head>
<body>
  <h2>PreTrain Live Training Dashboard — <code>{run_dir.name}</code></h2>
  <p style="color:#94a3b8;font-size:13px;">Auto-refreshes every 15s | Latest 5-Genre Val BPB: {latest_val_html or 'Pending first val check'}</p>
  <div class="cards">
    <div class="card"><div class="label">Progress</div><div class="val">{last['step']:,} / {total_steps:,} ({pct:.1f}%)</div></div>
    <div class="card"><div class="label">Tokens Trained</div><div class="val">{last['tokens_seen']/1e6:,.1f}M</div></div>
    <div class="card"><div class="label">Train Loss</div><div class="val">{last['loss']:.4f}</div></div>
    <div class="card"><div class="label">Best Val BPB</div><div class="val">{f'{best_val:.4f}' if best_val else '—'}</div></div>
    <div class="card"><div class="label">Throughput</div><div class="val">{last['tok_per_sec']:,.0f} tok/s</div></div>
    <div class="card"><div class="label">Peak VRAM / ETA</div><div class="val">{last['peak_vram_gb']:.2f} GB / {eta_min:.0f}m</div></div>
  </div>
  <div class="charts">
    <div class="panel"><h3>Training Cross-Entropy Loss (nats)</h3>{loss_svg}</div>
    <div class="panel"><h3>Held-Out 5-Genre Validation BPB (Weighted)</h3>{bpb_svg}</div>
    <div class="panel"><h3>Learning Rate (× 10⁻³)</h3>{lr_svg}</div>
    <div class="panel"><h3>Throughput (tokens / sec)</h3>{tps_svg}</div>
  </div>
</body>
</html>"""
    (run_dir / "dashboard.html").write_text(html, encoding="utf-8")
    summary = (
        f"[{run_dir.name}] step {last['step']:,}/{total_steps:,} ({pct:.1f}%) | "
        f"tok={last['tokens_seen']/1e6:,.1f}M | loss={last['loss']:.4f} | "
        f"best_val_bpb={f'{best_val:.4f}' if best_val else 'pending'} | "
        f"{last['tok_per_sec']:,.0f} tok/s | VRAM={last['peak_vram_gb']:.2f}GB | ETA={eta_min:.1f}m"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor PreTrain run & generate dashboard.html.")
    parser.add_argument("--run-dir", type=str, default="runs/stage1_139m_overnight_3080")
    parser.add_argument("--watch", action="store_true", help="Poll every 15 seconds continuously.")
    args = parser.parse_args()

    rdir = Path(args.run_dir)
    while True:
        msg = build_dashboard(rdir)
        print(msg, flush=True)
        if not args.watch:
            if (rdir / "dashboard.html").exists():
                print(f"Dashboard updated: {rdir / 'dashboard.html'}")
            break
        time.sleep(15)


if __name__ == "__main__":
    main()
