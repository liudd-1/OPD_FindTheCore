"""CPU unit tests for diagnostic script helpers (token vis / reward / prefix probe)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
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
    def generate(self, input_ids=None, max_new_tokens=4, return_dict_in_generate=False, output_scores=False, **kwargs):
        assert input_ids is not None
        out = input_ids
        scores = []
        for _ in range(max_new_tokens):
            logits = self.forward(out).logits[:, -1]
            nxt = logits.argmax(dim=-1, keepdim=True).clamp(0, self.emb.num_embeddings - 1)
            scores.append(logits)
            out = torch.cat([out, nxt], dim=-1)
        if return_dict_in_generate:
            return SimpleNamespace(sequences=out, scores=scores)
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


def test_token_vis_score_rollout_with_toy_models():
    torch.manual_seed(1)
    student = _ToyCausalLM()
    teacher = _ToyCausalLM()
    tokenizer = _ToyTokenizer()
    tokens, kl, entropy, ids = tv.score_rollout(
        student, teacher, tokenizer, "solve x", max_new_tokens=5, temperature=1.0, device="cpu"
    )
    assert len(tokens) == 5
    assert kl.shape == (5,)
    assert entropy.shape == (5,)
    assert len(ids) == 5


def test_token_vis_score_rollout_empty_response_raises():
    class _EmptyGen(_ToyCausalLM):
        def generate(self, input_ids=None, max_new_tokens=4, return_dict_in_generate=False, **kwargs):
            if return_dict_in_generate:
                return SimpleNamespace(sequences=input_ids, scores=[])
            return input_ids

    with pytest.raises(RuntimeError, match="empty response"):
        tv.score_rollout(_EmptyGen(), _ToyCausalLM(), _ToyTokenizer(), "x", 4, 1.0, "cpu")


def test_natural_reward_generate_and_score_with_toy_model():
    torch.manual_seed(2)
    model = _ToyCausalLM()
    tokenizer = _ToyTokenizer()
    text, reward, n_tok = nrd.generate_and_score(model, tokenizer, "prompt", max_new_tokens=4, temperature=1.0, device="cpu")
    assert isinstance(text, str)
    assert n_tok == 4
    assert isinstance(reward, float)


def test_grad_diag_hook_offline_summary(tmp_path: Path):
    import importlib.util

    path = ROOT / "diagnostics" / "05_mopd_grad_diag" / "grad_diag_hook.py"
    spec = importlib.util.spec_from_file_location("grad_diag_hook_ut", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    gd = mod._load_grad_diag()
    torch.manual_seed(0)
    model = mod.Tiny(n=32)
    x = torch.randn(4, 32)
    domain_losses = {}
    for i, d in enumerate(("math", "code", "if", "science")):
        y = model(x + 0.01 * i)
        domain_losses[d] = {"kl": (y**2).mean(), "policy": (y.tanh() ** 2).mean()}
    diag = gd.MOPDGradientDiagnoser(every=1, output_dir=tmp_path)
    summary = diag.run(step=3, model=model, domain_losses=domain_losses)
    assert summary is not None
    assert len(summary["names"]) == 8


def test_token_vis_main_smoke(tmp_path: Path, monkeypatch):
    student = _ToyCausalLM()
    teacher = _ToyCausalLM()
    tokenizer = _ToyTokenizer()

    class _AM:
        @staticmethod
        def from_pretrained(*a, **k):
            return student if "1.7" in str(a[0]) or a[0].endswith("1.7B") else teacher

    class _AT:
        @staticmethod
        def from_pretrained(*a, **k):
            return tokenizer

    monkeypatch.setattr(tv, "AutoModelForCausalLM", _AM)
    monkeypatch.setattr(tv, "AutoTokenizer", _AT)
    monkeypatch.setattr(
        tv.plt,
        "subplots",
        lambda *a, **k: (
            SimpleNamespace(tight_layout=lambda: None, savefig=lambda *a, **k: Path(a[0]).write_bytes(b"x")),
            SimpleNamespace(
                plot=lambda *a, **k: None,
                scatter=lambda *a, **k: None,
                annotate=lambda *a, **k: None,
                set_xlabel=lambda *a, **k: None,
                set_ylabel=lambda *a, **k: None,
                set_title=lambda *a, **k: None,
                twinx=lambda: SimpleNamespace(
                    plot=lambda *a, **k: None,
                    set_ylabel=lambda *a, **k: None,
                    get_legend_handles_labels=lambda: ([], []),
                ),
                legend=lambda *a, **k: None,
                get_legend_handles_labels=lambda: ([], []),
            ),
        ),
    )
    monkeypatch.setattr(tv.plt, "close", lambda *a, **k: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "token_vis.py",
            "--student-model",
            "Qwen/Qwen3-1.7B",
            "--teacher-model",
            "Qwen/Qwen3-8B",
            "--max-new-tokens",
            "4",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--output-dir",
            str(tmp_path),
        ],
    )
    tv.main()
    assert (tmp_path / "top_kl_tokens.json").exists()


def test_natural_reward_main_smoke(tmp_path: Path, monkeypatch):
    model = _ToyCausalLM()
    tokenizer = _ToyTokenizer()
    parquet = tmp_path / "train.parquet"
    pd.DataFrame({"prompt": ["q1", "q2"]}).to_parquet(parquet)

    class _AM:
        @staticmethod
        def from_pretrained(*a, **k):
            return model

    class _AT:
        @staticmethod
        def from_pretrained(*a, **k):
            return tokenizer

    monkeypatch.setattr(nrd, "AutoModelForCausalLM", _AM)
    monkeypatch.setattr(nrd, "AutoTokenizer", _AT)
    monkeypatch.setattr(nrd, "plot_stats", lambda diffs, out_dir: Path(out_dir).mkdir(parents=True, exist_ok=True))
    # Avoid fragile numpy percentile path under dual-imported numpy in this CI image.
    monkeypatch.setattr(nrd.np, "percentile", lambda arr, q: float(sorted(arr)[0 if q <= 50 else -1]))
    monkeypatch.setattr(nrd.np, "median", lambda arr: float(sorted(arr)[len(arr) // 2]))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "natural_reward_diff.py",
            "--train-file",
            str(parquet),
            "--num-prompts",
            "2",
            "--max-new-tokens",
            "3",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--output-dir",
            str(tmp_path / "out"),
        ],
    )
    nrd.main()
    assert (tmp_path / "out" / "summary.json").exists()
    assert (tmp_path / "out" / "per_prompt.json").exists()


def test_prefix_main_smoke(tmp_path: Path, monkeypatch):
    student = _ToyCausalLM()
    teacher = _ToyCausalLM()
    tokenizer = _ToyTokenizer()

    class _AM:
        @staticmethod
        def from_pretrained(*a, **k):
            return student if "1.7" in str(a[0]) else teacher

        def to(self, *a, **k):
            return self

        def eval(self):
            return self

    # from_pretrained returns modules that already support .to().eval() via nn.Module
    class _Loader:
        @staticmethod
        def from_pretrained(*a, **k):
            m = student if "1.7" in str(a[0]) else teacher
            return m

    class _AT:
        @staticmethod
        def from_pretrained(*a, **k):
            return tokenizer

    monkeypatch.setattr(ptj, "AutoModelForCausalLM", _Loader)
    monkeypatch.setattr(ptj, "AutoTokenizer", _AT)
    monkeypatch.setattr(ptj, "plot_case", lambda result, out_path: Path(out_path).write_bytes(b"x"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prefix_truncation_js.py",
            "--student-model",
            "Qwen/Qwen3-1.7B",
            "--teacher-model",
            "Qwen/Qwen3-8B",
            "--max-new-tokens",
            "4",
            "--topk",
            "8",
            "--device",
            "cpu",
            "--dtype",
            "float32",
            "--output-dir",
            str(tmp_path),
        ],
    )
    ptj.main()
    assert (tmp_path / "summary.json").exists()


def test_grad_diag_hook_main(tmp_path: Path, monkeypatch, capsys):
    import importlib.util

    path = ROOT / "diagnostics" / "05_mopd_grad_diag" / "grad_diag_hook.py"
    spec = importlib.util.spec_from_file_location("grad_diag_hook_main_ut", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    monkeypatch.setattr(
        sys,
        "argv",
        ["grad_diag_hook.py", "--step", "2", "--output-dir", str(tmp_path), "--seed", "0"],
    )
    mod.main()
    assert any(tmp_path.glob("grad_diag_step_*.json"))
