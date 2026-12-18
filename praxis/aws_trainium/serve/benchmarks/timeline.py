"""Draw the timeline of one prediction of a traced ``periodic_chunked`` session.

The input is the ``client.jsonl`` of ``client.py --trace`` against a server
started with ``PRAXIS_TRN_TRACE=1`` (spans of the host and of the worker
operations) or ``PRAXIS_TRN_PHASE_TIMING=1`` (also the phases inside the
worker operations: VAE groups, trunk passes, expert steps). All the times are
``time.monotonic()`` of one host (:mod:`praxis.aws_trainium.trace`).

The chart has one row per lane:

- ``robot``: the execution of the previous chunk, from the answer of the
  previous prediction to the send of the prediction sample (the pose of the
  end of the chunk), the stall until the answer, then the next chunk.
- ``client``: the encode of each request and its round trip.
- ``server``: the event loop (decode, queue, reply).
- ``infer``: the inference thread (precompute, policy call, worker calls).
  Nested spans go on sub-rows.
- ``neuron``: the operations of the rank 0 worker and their phases.

The vertical lines are the samples of the client, one per 15 Hz tick. The
top panel shows the whole chunk cycle, the bottom panel the last ticks
before the prediction and the stall. The time axis is in ms from the send of
the prediction sample.

Usage (matplotlib is not a dependency of praxis)::

    uv run --with matplotlib python -m praxis.aws_trainium.serve.benchmarks.timeline \\
        outputs/bench/trace/client.jsonl --out outputs/bench/trace/timeline.png
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

#: The span categories, their fill and their legend label. Slots 1 to 3 of
#: the validated categorical palette, gray for the host and the waits.
CATEGORIES = {
    "vae": ("#257de0", "VAE encode"),
    "trunk": ("#f47230", "video trunk (E0, D0, E1)"),
    "expert": ("#00b894", "action expert (K/V, A0, A1)"),
    "host": ("#8c8c8c", "host compute"),
    "wait": ("#e7e7e7", "wait / round trip"),
}
EXEC_COLOR = "#d6d6d6"
STALL_COLOR = "#dc3c3d"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
LANES = ("robot", "client", "server", "infer", "neuron")
ROW_H = 0.8


def category(name: str, lane: str = "") -> str:
    """Return the category of a span name on its lane."""
    n = name.removeprefix("call ").removeprefix("submit ")
    if name.startswith("wait ") or name in ("queue", "round trip"):
        return "wait"
    if n.startswith(("vae", "encode", "stream_", "anchor encode", "window ")):
        return "vae"
    # A worker ``sample`` runs the trunk and the expert, the trunk first.
    sample_op = n == "sample" and (lane == "neuron" or name != n)
    if n in ("E0", "D0", "E1", "trunk", "plan") or sample_op:
        return "trunk"
    if n in ("expert_kv", "expert_steps", "finish", "A0", "A1"):
        return "expert"
    return "host"


@dataclass
class Span:
    name: str
    lane: str
    t0: float
    t1: float
    level: int = 0


def load(path: Path) -> list[dict]:
    lines = []
    for raw in path.read_text().splitlines():
        raw = raw.strip()
        if raw.startswith("{"):
            line = json.loads(raw)
            if str(line.get("schedule", "")).startswith("periodic_chunked"):
                lines.append(line)
    return lines


def pick(lines: list[dict], session: int | None, sample: int | None):
    """Return the session lines, the prediction line and the previous prediction."""
    sessions = sorted({ln["session"] for ln in lines})
    if not sessions:
        raise SystemExit("no periodic_chunked line in the input")
    s = sessions[-1] if session is None else session
    mine = [ln for ln in lines if ln["session"] == s]
    preds = [ln for ln in mine if ln.get("rows")]
    if sample is None:
        # The second hit of the session: its previous chunk is a whole one.
        hits = [ln for ln in preds if ln.get("rtc_plan") == "hit"]
        target = hits[1] if len(hits) > 1 else (hits or preds)[-1]
    else:
        target = next(ln for ln in preds if ln["sample"] == sample)
    before = [ln for ln in preds if ln["sample"] < target["sample"]]
    return mine, target, (before[-1] if before else None)


def spans_of(lines: list[dict]) -> list[Span]:
    """Return the client spans of each line and the server spans they carry."""
    out = []
    for ln in lines:
        if ln.get("t_serialize") is not None:
            out.append(Span("serialize", "client", ln["t_serialize"], ln["t_send"]))
        out.append(Span("round trip", "client", ln["t_send"], ln["t_recv"]))
        for e in ln.get("events") or []:
            if e["l"] in LANES:
                out.append(Span(e["n"], e["l"], e["t0"], e["t1"]))
    return out


def stack(spans: list[Span]) -> int:
    """Set the level of each span of one lane (nested spans go one level down)."""
    open_: list[Span] = []
    depth = 0
    for sp in sorted(spans, key=lambda x: (x.t0, -x.t1)):
        open_ = [o for o in open_ if o.t1 > sp.t0 + 1e-7]
        sp.level = len(open_)
        open_.append(sp)
        depth = max(depth, sp.level + 1)
    return depth


def draw(lines: list[dict], target: dict, prev: dict | None, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    zero = target["t_send"]
    exec_start = prev["t_recv"] if prev else target["t_send"] - 1.6
    stall = (target["t_recv"] - target["t_send"]) * 1e3
    spans = [sp for sp in spans_of(lines) if sp.t1 >= exec_start - 0.2]
    spans.append(Span("execution", "robot", exec_start, target["t_send"]))
    spans.append(Span("stall", "robot", target["t_send"], target["t_recv"]))
    spans.append(Span("execution", "robot", target["t_recv"], target["t_recv"] + 1.6))

    # The rows: one per level of each lane, the lanes from top to bottom.
    rows: dict[tuple[str, int], float] = {}
    labels: list[tuple[float, str]] = []
    y = 0.0
    for lane in LANES:
        mine = [sp for sp in spans if sp.lane == lane]
        depth = stack(mine) if lane in ("infer", "neuron") else 1
        if lane not in ("infer", "neuron"):
            for sp in mine:
                sp.level = 0
        labels.append((y + (depth - 1) / 2, lane))
        for level in range(max(depth, 1)):
            rows[(lane, level)] = y
            y += 1
        y += 0.4
    ticks = [(ln["t_send"] - zero) * 1e3 for ln in lines]

    windows = [
        ((exec_start - zero) * 1e3 - 60, (target["t_recv"] - zero) * 1e3 + 250),
        (-4 * 1e3 / 15, (target["t_recv"] - zero) * 1e3 + 40),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(16, 2.2 + 0.32 * y * 2), dpi=150)
    for ax, (x0, x1) in zip(axes, windows, strict=True):
        span_ms = x1 - x0
        for t in ticks:
            if x0 <= t <= x1:
                ax.axvline(t, color=GRID, lw=0.8, zorder=0)
        for sp in spans:
            a, b = (sp.t0 - zero) * 1e3, (sp.t1 - zero) * 1e3
            if b < x0 or a > x1:
                continue
            yy = rows[(sp.lane, sp.level)]
            if sp.lane == "robot":
                color = STALL_COLOR if sp.name == "stall" else EXEC_COLOR
            else:
                color = CATEGORIES[category(sp.name, sp.lane)][0]
            ax.broken_barh(
                [(a, max(b - a, span_ms * 0.0008))],
                (yy, ROW_H),
                facecolors=color,
                edgecolors="white",
                linewidth=0.6,
                zorder=2,
            )
            if b - a > span_ms * 0.035:
                text = sp.name if sp.name != "stall" else f"stall {stall:.0f} ms"
                if b - a < span_ms * 0.07:
                    text = text[:6]
                dark = color in (EXEC_COLOR, CATEGORIES["wait"][0])
                ax.text(
                    (max(a, x0) + min(b, x1)) / 2,
                    yy + ROW_H / 2,
                    text,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color=INK if dark else "white",
                    clip_on=True,
                    zorder=3,
                )
        ax.set_xlim(x0, x1)
        ax.set_ylim(y, -0.4)
        ax.set_yticks([c + ROW_H / 2 for c, _ in labels], [n for _, n in labels])
        ax.tick_params(axis="y", length=0, labelcolor=INK2)
        ax.tick_params(axis="x", colors=INK2, labelsize=8)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.set_xlabel("ms from the send of the prediction sample", color=INK2)
    axes[1].set_title("zoom: the last ticks and the stall", color=INK2, fontsize=9)
    t = target.get("timing") or {}
    axes[0].set_title(
        f"session {target['session']}, prediction at sample {target['sample']} "
        f"(plan {target.get('rtc_plan')}): stall {stall:.0f} ms (client round trip), "
        f"served {t.get('served_ms')} ms, plan {target.get('plan_ms')} ms. "
        "Vertical lines: client samples (15 Hz)",
        color=INK,
        fontsize=10,
        loc="left",
    )
    handles = [Patch(color=c, label=label) for c, label in CATEGORIES.values()]
    handles += [
        Patch(color=EXEC_COLOR, label="robot: chunk execution"),
        Patch(color=STALL_COLOR, label="robot: stall"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("jsonl", type=Path, help="client.jsonl of client.py --trace")
    ap.add_argument(
        "--out", type=Path, default=None, help="PNG (default: next to the input)"
    )
    ap.add_argument("--session", type=int, default=None, help="default: the last one")
    ap.add_argument(
        "--sample", type=int, default=None, help="the prediction (default: the 2nd hit)"
    )
    args = ap.parse_args(argv)
    lines = load(args.jsonl)
    mine, target, prev = pick(lines, args.session, args.sample)
    if not any(ln.get("events") for ln in mine):
        raise SystemExit(
            "the lines hold no events: run the server with PRAXIS_TRN_TRACE=1 "
            "and the client with --trace"
        )
    out = args.out or args.jsonl.with_name(
        f"timeline_s{target['session']}_{target['sample']}.png"
    )
    draw(mine, target, prev, out)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
