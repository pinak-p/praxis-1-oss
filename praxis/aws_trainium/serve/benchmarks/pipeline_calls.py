"""Time the calls of the Trainium pipeline without the server.

Opens ``--sessions`` sessions of :class:`praxis.aws_trainium.pipeline.TrainiumPipeline`
on the observations ``praxis.bimanual.warmup_obs(0 .. calls - 1)`` (depths
0, 1, 1, ... with ``max_context_chunks`` 1) and prints one JSON line per
call: the depth, the wall time of ``session.step`` (``call_ms``) and the
engine times of the call (``sample_ms``, ``encode_ms``; with
``PRAXIS_TRN_PHASE_TIMING=1`` also the sampler phases). The first session
compiles on a cold cache; read the later sessions.

With ``--save DIR`` each call's normalized actions and commands go to
``DIR/s<session>_call<call>.pt``, so two runs (for example the two layouts)
can be compared bit for bit.

Usage::

    python -m praxis.aws_trainium.serve.benchmarks.pipeline_calls --layout shared \\
        --checkpoint checkpoints/praxis-1-yam-mxfp8
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

PROMPT = "Pick up the pen from the center of the table, then place the pen in the bag"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/praxis-1-yam"))
    ap.add_argument("--vae-weights", type=Path, default=Path("weights/Wan2.2_VAE.pth"))
    ap.add_argument("--text-encoder", type=Path, default=Path("weights/Qwen3.5-2B"))
    ap.add_argument("--cache", type=Path, default=Path("outputs/neuron_cache"))
    ap.add_argument("--platform-target", default="auto")
    ap.add_argument("--layout", default="shared", choices=("shared", "per_depth"))
    ap.add_argument("--text-key-pack", default="on", choices=("on", "off"))
    ap.add_argument("--sessions", type=int, default=2)
    ap.add_argument("--calls", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument(
        "--save", type=Path, help="save the actions and commands of each call here"
    )
    args = ap.parse_args(argv)
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    import torch

    from praxis import bimanual
    from praxis.aws_trainium.environment import resolve_platform_target
    from praxis.aws_trainium.pipeline import SamplerSettings, TrainiumPipeline
    from praxis.aws_trainium.runtime import NeuronEngine
    from praxis.aws_trainium.text import CPUTextEncoder

    text = CPUTextEncoder(args.text_encoder)
    t0 = time.monotonic()
    engine = NeuronEngine(
        checkpoint=args.checkpoint,
        vae_weights=args.vae_weights,
        cache=args.cache,
        platform_target=resolve_platform_target(args.platform_target),
        text_capacity=64,
        text_key_pack=args.text_key_pack == "on",
        layout=args.layout,
    )
    print(json.dumps(dict(engine_ready_s=round(time.monotonic() - t0, 1))), flush=True)
    if args.save is not None:
        args.save.mkdir(parents=True, exist_ok=True)
    try:
        pipe = TrainiumPipeline(
            args.checkpoint, None, engine, sampler=SamplerSettings(), text=text
        )
        for s in range(args.sessions):
            session = pipe.session(
                prompt=args.prompt,
                seed=args.seed,
                max_context_chunks=1,
                control_mode="none",
                exec_horizon=24,
                skip_last_video=True,
            )
            for call in range(args.calls):
                obs = bimanual.warmup_obs(call)
                t1 = time.monotonic()
                result = session.step(obs)
                call_ms = (time.monotonic() - t1) * 1e3
                times = {k: round(v, 1) for k, v in engine.timings.items()}
                print(
                    json.dumps(
                        dict(
                            session=s,
                            call=call,
                            depth=result.depth,
                            call_ms=round(call_ms, 1),
                            **times,
                        )
                    ),
                    flush=True,
                )
                if args.save is not None:
                    torch.save(
                        dict(
                            depth=result.depth,
                            pred_action_norm=result.pred_action_norm.detach().cpu(),
                            commands=result.commands,
                        ),
                        args.save / f"s{s}_call{call:02d}.pt",
                    )
    finally:
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
