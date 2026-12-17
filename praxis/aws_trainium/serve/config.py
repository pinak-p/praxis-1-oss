"""The serve config of the Neuron server: load, override and validate.

It imports neither torch nor the Neuron SDK, so the entry point can set
``neuron.tp_degree`` before the model modules import
(:mod:`praxis.aws_trainium.parallelism`).

Example:

    >>> cfg = load_config("praxis/aws_trainium/configs/serve_yam.yaml",
    ...                   ["neuron.tp_degree=4"])
    >>> neuron_settings(cfg)["tp_degree"]
    4
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import yaml

from praxis.aws_trainium.parallelism import DEFAULT_TP_DEGREE, parse_tp_degree

#: The defaults of the ``neuron`` block of a serve config. ``core_offsets`` of
#: None is ``[0, tp_degree]``: the first core of the groups of ``tp_degree`` cores.
NEURON_DEFAULTS: dict = {
    "platform_target": "auto",
    "cache": "outputs/neuron_cache",
    "text_capacity": 64,
    "text_key_pack": True,
    "layout": "shared",
    "tp_degree": DEFAULT_TP_DEGREE,
    "core_offsets": None,
}


def load_config(path: str | Path, overrides: Sequence[str] = ()) -> dict:
    """Read a YAML config and apply ``key.sub=value`` overrides (YAML values)."""
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def neuron_settings(cfg: dict) -> dict:
    """Return the ``neuron`` block with the defaults, checked.

    Raises ``ValueError`` for an unknown key or an unsupported ``tp_degree``.
    ``core_offsets`` is resolved: ``[0, tp_degree]`` when the config sets none.
    """
    n = {**NEURON_DEFAULTS, **(cfg.get("neuron") or {})}
    unknown = sorted(set(n) - set(NEURON_DEFAULTS))
    if unknown:
        raise ValueError(
            f"Unknown neuron settings {unknown}; known: {sorted(NEURON_DEFAULTS)}"
        )
    n["tp_degree"] = parse_tp_degree(n["tp_degree"])
    if n["core_offsets"] is None:
        n["core_offsets"] = [0, n["tp_degree"]]
    return n
