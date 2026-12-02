"""docs/model.svg must name every tensor the telemetry records (so the diagram can't silently go stale)."""

import re
from pathlib import Path

import pandas as pd

from instab.trainer import Trainer, new_run_dir

SVG = Path(__file__).resolve().parent.parent / "docs" / "model.svg"


def _pattern(name: str) -> str:
    """transformer.h.3.attn.c_q.weight -> transformer.h.i.attn.c_q ; value_embeds.1.weight -> value_embeds.i"""
    name = re.sub(r"\.weight$", "", name)
    return re.sub(r"(?<=\.)\d+(?=\.|$)", "i", name)


def test_diagram_names_every_recorded_tensor(tiny):
    cfg = tiny("runtime.max_steps=1", "model.depth=4", run_id="diagram", steps=5)
    rd = new_run_dir(cfg)
    Trainer(cfg, rd).run()
    t = pd.concat(pd.read_parquet(p) for p in (rd / "stats").glob("tensors_*.parquet"))
    text = re.sub(r"<[^>]+>", " ", SVG.read_text())          # the diagram's visible text
    text = text.replace("&amp;", "&")
    patterns = {_pattern(n) for n in t["name"].unique()}
    assert len(patterns) >= 15
    missing = sorted(p for p in patterns if p not in text)
    assert missing == [], f"tensor names not shown in docs/model.svg (update docs/make_model_diagram.py): {missing}"
    kinds_missing = sorted(k for k in t["kind"].unique() if k not in text)
    assert kinds_missing == [], f"kinds not shown in docs/model.svg: {kinds_missing}"


def test_value_embedding_layers_match_the_diagram():
    from instab.model import has_ve
    assert [i for i in range(8) if has_ve(i, 8)] == [1, 3, 5, 7]   # the diagram says "blocks 1, 3, 5, 7"
