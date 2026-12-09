"""CPU unit tests for diagnostic script helpers (token vis / reward / prefix probe)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "diagnostics" / "01_token_vis"))
sys.path.insert(0, str(ROOT / "diagnostics" / "02_natural_reward_diff"))
sys.path.insert(0, str(ROOT / "diagnostics" / "03_prefix_truncation_js"))

import natural_reward_diff as nrd  # noqa: E402
import prefix_truncation_js as ptj  # noqa: E402
import token_vis as tv  # noqa: E402


def test_per_token_kl_identity_and_sign():
    s = torch.tensor([-0.2, -1.0, -0.5])
    t = torch.tensor([-0.2, -0.5, -1.5])
    kl = tv.per_token_kl(s, t)
    assert torch.allclose(kl, s - t)
    assert torch.allclose(tv.per_token_kl(s, s), torch.zeros_like(s))


def test_token_vis_plot_sequence(tmp_path: Path, monkeypatch):
    tokens = ["a", "b", "c", "d"]
    kl = np.array([0.1, 0.9, 0.2, 0.4], dtype=np.float64)
    entropy = np.array([1.0, 1.5, 0.8, 1.1], dtype=np.float64)
    out = tmp_path / "token_vis.png"
    saved = {}

    class _Fig:
        def tight_layout(self):
            return None

        def savefig(self, path, dpi=160):
            Path(path).write_bytes(b"png")
            saved["path"] = Path(path)

    class _Ax:
        def plot(self, *a, **k):
            return None

        def scatter(self, *a, **k):
            return None

        def annotate(self, *a, **k):
            return None

        def set_xlabel(self, *a, **k):
            return None

        def set_ylabel(self, *a, **k):
            return None

        def set_title(self, *a, **k):
            return None

        def twinx(self):
            return self

        def legend(self, *a, **k):
            return None

        def get_legend_handles_labels(self):
            return [], []

    monkeypatch.setattr(tv.plt, "subplots", lambda *a, **k: (_Fig(), _Ax()))
    monkeypatch.setattr(tv.plt, "close", lambda *a, **k: None)
    tv.plot_sequence(tokens, kl, entropy, top_idx=np.array([1, 3]), out_path=out, title="ut")
    assert saved["path"] == out
    assert out.exists()


def test_extract_prompts_plain_and_chat_json():
    df = pd.DataFrame(
        {
            "prompt": [
                "plain question",
                json.dumps([{"role": "user", "content": "from chat"}]),
                json.dumps({"not": "list"}),
                123,
            ]
        }
    )
    prompts = nrd.extract_prompts(df, limit=10)
    assert prompts[0] == "plain question"
    assert prompts[1] == "from chat"
    assert "not" in prompts[2] or prompts[2].startswith("{")
    assert prompts[3] == "123"
    assert len(nrd.extract_prompts(df, limit=2)) == 2


def test_extract_prompts_uses_first_column_fallback():
    df = pd.DataFrame({"q": ["alpha", "beta"]})
    assert nrd.extract_prompts(df, limit=1) == ["alpha"]


def test_natural_reward_plot_stats(tmp_path: Path, monkeypatch):
    diffs = np.linspace(-1.0, 1.0, 20)
    saved = {}

    class _Fig:
        def tight_layout(self):
            return None

        def savefig(self, path, dpi=160):
            Path(path).write_bytes(b"png")
            saved["path"] = Path(path)

    class _Ax:
        def hist(self, *a, **k):
            return None

        def axvline(self, *a, **k):
            return None

        def set_title(self, *a, **k):
            return None

        def set_xlabel(self, *a, **k):
            return None

        def set_ylabel(self, *a, **k):
            return None

        def legend(self, *a, **k):
            return None

        def plot(self, *a, **k):
            return None

    monkeypatch.setattr(nrd.plt, "subplots", lambda *a, **k: (_Fig(), [_Ax(), _Ax()]))
    monkeypatch.setattr(nrd.plt, "close", lambda *a, **k: None)
    nrd.plot_stats(diffs, tmp_path)
    assert saved["path"] == tmp_path / "natural_reward_diff.png"


class _Batch(dict):
    def to(self, device):
        return self


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab=32, hidden=8):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.lm = nn.Linear(hidden, vocab)

    def forward(self, input_ids, **kwargs):
        if isinstance(input_ids, torch.Tensor) and input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        logits = self.lm(self.emb(input_ids))
        return SimpleNamespace(logits=logits)

    @torch.no_grad()
    def generate(self, input_ids=None, max_new_tokens=4, **kwargs):
        assert input_ids is not None
        out = input_ids
        for _ in range(max_new_tokens):
            logits = self.forward(out).logits[:, -1]
            nxt = logits.argmax(dim=-1, keepdim=True).clamp(0, self.emb.num_embeddings - 1)
            out = torch.cat([out, nxt], dim=-1)
        return out


class _ToyTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return messages[0]["content"]

    def __call__(self, text, return_tensors="pt"):
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        return _Batch(input_ids=ids)

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


def test_prefix_truncation_analyze_one_with_toy_models(tmp_path: Path, monkeypatch):
    torch.manual_seed(0)
    student = _ToyCausalLM()
    teacher = _ToyCausalLM()
    tokenizer = _ToyTokenizer()
    result = ptj.analyze_one(
        student,
        teacher,
        tokenizer,
        prompt="2+2?",
        prefix_ratio=0.5,
        topk=8,
        max_new_tokens=6,
        temperature=1.0,
        device="cpu",
    )
    assert result is not None
    assert result["resp_len"] == 6
    assert result["kept_tokens"] == 3
    assert result["prefix_influence_sign"] in {"positive", "negative"}
    assert result["token_loss"].shape == (6,)
    plot_path = tmp_path / "prefix.png"
    saved = {}

    class _Fig:
        def tight_layout(self):
            return None

        def savefig(self, path, dpi=160):
            Path(path).write_bytes(b"png")
            saved["path"] = Path(path)

        def suptitle(self, *a, **k):
            return None

    class _Ax:
        def plot(self, *a, **k):
            return None

        def axvline(self, *a, **k):
            return None

        def legend(self, *a, **k):
            return None

        def set_ylabel(self, *a, **k):
            return None

        def set_xlabel(self, *a, **k):
            return None

    monkeypatch.setattr(ptj.plt, "subplots", lambda *a, **k: (_Fig(), [_Ax(), _Ax()]))
    monkeypatch.setattr(ptj.plt, "close", lambda *a, **k: None)
    ptj.plot_case(result, plot_path)
    assert saved["path"] == plot_path


def test_prefix_rollout_returns_prompt_and_full():
    student = _ToyCausalLM()
    tokenizer = _ToyTokenizer()
    prompt_ids, full = ptj.rollout(student, tokenizer, "hi", max_new_tokens=3, temperature=1.0, device="cpu")
    assert prompt_ids.shape[-1] == 4
    assert full.shape[-1] == 7
