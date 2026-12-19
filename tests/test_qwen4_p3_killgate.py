"""Strictly CPU-only adversarial audit & unit tests for src/qwen4_p3_killgate.py."""

from __future__ import annotations

import hashlib
import json
import math
import py_compile
import re
import sys
import tempfile
import unittest
from decimal import Decimal, getcontext
from pathlib import Path
from unittest import mock

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# CRITICAL: Force CPU-only execution before importing models/harness (never touch 35B Metal GPU)
mx.set_default_device(mx.cpu)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
TARGET_SCRIPT = SRC_DIR / "qwen4_p3_killgate.py"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mlx_lm.generate import generate  # noqa: E402
from mlx_lm.models.cache import ArraysCache  # noqa: E402
from mlx_lm.models.qwen3_5.config import ModelArgs as Qwen35ModelArgs  # noqa: E402
from mlx_lm.models.qwen3_5.model import Model as Qwen35Model  # noqa: E402
from mlx_lm.models.qwen4_exp.config import ModelArgs as Qwen4ModelArgs  # noqa: E402
from mlx_lm.models.qwen4_exp.model import Model as Qwen4Model  # noqa: E402
from mlx_lm.tokenizer_utils import TokenizerWrapper  # noqa: E402

import qwen4_p3_killgate as p3  # noqa: E402
from qwen4_combined_stack_test import PrefillPLECache  # noqa: E402
from qwen4_pass2_common import PINNED_PYTHON_FILES, save_json_atomic  # noqa: E402
from qwen4_setup_probe import MmapNGramEmbedding, build_tensor_catalog  # noqa: E402

# Baseline SHA-256 digests of the 5 pinned Python files (must NEVER be modified)
EXPECTED_PINNED_SHA256: dict[str, str] = {
    "bench_nvme_atom_io.py": "867e4e6d7f6a2451f95f8f953f49663ad009838b58a32007f9d2d764888038aa",
    "gate1_5_hybrid_hotcore.py": "275e828114f6c8d8c7ec65a6d3aa0b3b6281c257a8b61f22e6b379b1aabd727b",
    "gate1_atom_oracle.py": "0ab0b3aa1ab738074e4cdc50a69c8b9d909e05fb8da9c0d53bfea0bfc2b81972",
    "hypertile_klt_gate1.py": "2f71fe131561805107c7c1fee3d3bdc0ce358d0768b7296bf94eea1b0e269786",
    "qwen4_setup_probe.py": "f0d0853097f6eb45cfe1d3630285410d75c15d4fd14b64905d74f7f5e2c00941",
}


# ---------------------------------------------------------------------------
# Deterministic Tiny CPU Model & Tokenizer Builders
# ---------------------------------------------------------------------------
class _TinyDetokenizer:
    def __init__(self, tokenizer=None) -> None:
        self.last_segment = ""

    def reset(self) -> None:
        self.last_segment = ""

    def add_token(self, token: int) -> None:
        t = int(token)
        if 3 <= t <= 28:
            self.last_segment = chr(65 + (t - 3))
        elif 29 <= t <= 38:
            self.last_segment = str(t - 29)
        else:
            self.last_segment = " "

    def finalize(self) -> None:
        self.last_segment = ""


class _RawWordTokenizer:
    """Minimal word/letter tokenizer compatible with `TokenizerWrapper` and `mlx_lm.generate.generate`."""

    bos_token = None
    eos_token_id = 2
    eos_token_ids = {2}
    chat_template = None

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = int(vocab_size)
        # Map A..Z -> 3..28, ' A'..' Z' -> 40..65, 0..9 -> 29..38
        self._fixed: dict[str, int] = {}
        for i in range(26):
            ch = chr(65 + i)
            self._fixed[ch] = 3 + i
            self._fixed[f" {ch}"] = 40 + i
        for d in range(10):
            self._fixed[str(d)] = 29 + d

    def get_vocab(self) -> dict[str, int]:
        return dict(self._fixed)

    def apply_chat_template(
        self,
        messages,
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        out = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        if add_generation_prompt:
            out += "\nassistant:"
        return out

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._fixed:
            return [self._fixed[text]]
        words = re.findall(r"\S+", text)
        if not words:
            return [3]
        toks: list[int] = []
        for w in words:
            if w in self._fixed:
                toks.append(self._fixed[w])
            else:
                h = 66 + (sum((i + 1) * ord(ch) for i, ch in enumerate(w)) % max(1, self.vocab_size - 66))
                toks.append(h)
        return toks

    def decode(self, ids) -> str:
        detok = _TinyDetokenizer()
        parts = []
        for i in ids:
            detok.add_token(int(i))
            parts.append(detok.last_segment)
        return "".join(parts)


def _make_tiny_tokenizer(vocab_size: int = 128) -> TokenizerWrapper:
    return TokenizerWrapper(
        _RawWordTokenizer(vocab_size=vocab_size),
        detokenizer_class=_TinyDetokenizer,
        eos_token_ids={2},
    )


def _make_tiny_qwen4(
    *,
    num_hidden_layers: int = 8,
    hidden_size: int = 64,
    vocab_size: int = 128,
    num_experts: int = 8,
    num_experts_per_tok: int = 4,
    ple_layer_ids: list[int] | None = None,
    quantize_4bit: bool = False,
    seed: int = 17,
) -> Qwen4Model:
    mx.set_default_device(mx.cpu)
    mx.random.seed(seed)
    if ple_layer_ids is None:
        ple_layer_ids = [2] if num_hidden_layers >= 2 else []
    args = Qwen4ModelArgs(
        model_type="qwen4_exp",
        text_config={
            "hidden_size": hidden_size,
            "num_hidden_layers": num_hidden_layers,
            "full_attention_interval": min(4, num_hidden_layers),
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": hidden_size // 4,
            "vocab_size": vocab_size,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 1.0},
            "eos_token_id": 2,
            "num_experts": num_experts,
            "num_experts_per_tok": num_experts_per_tok,
            "moe_intermediate_size": hidden_size,
            "shared_expert_intermediate_size": hidden_size,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": hidden_size // 4,
            "linear_value_head_dim": hidden_size // 4,
            "linear_conv_kernel_dim": 4,
            "hc_count": 4,
            "hc_lowrank": hidden_size,
            "indexer_n_heads": 3,
            "indexer_kv_heads": 1,
            "indexer_head_dim": hidden_size // 4,
            "indexer_budget": 16,
            "indexer_compress_ratio": 4,
            "ngram_size": 3,
            "heads_per_ngram": 4,
            "ngram_vocab_size_base": 17,
            "ple_embed_dim": hidden_size,
            "ple_layer_ids": ple_layer_ids,
            "sparse_attention": False,
        },
    )
    model = Qwen4Model(args)
    if quantize_4bit:
        nn.quantize(
            model,
            group_size=64,
            bits=4,
            class_predicate=lambda p, mod: (
                not isinstance(mod, nn.Embedding)
                and hasattr(mod, "to_quantized")
                and model.quant_predicate(p, mod)
            ),
        )
    mx.eval(model.parameters())
    return model


def _make_tiny_qwen35(
    *,
    num_hidden_layers: int = 8,
    hidden_size: int = 64,
    vocab_size: int = 128,
    moe: bool = True,
    bf16: bool = False,
    seed: int = 29,
) -> Qwen35Model:
    mx.set_default_device(mx.cpu)
    mx.random.seed(seed)
    text_cfg: dict[str, object] = {
        "hidden_size": hidden_size,
        "intermediate_size": hidden_size * 2,
        "num_hidden_layers": num_hidden_layers,
        "full_attention_interval": min(4, num_hidden_layers),
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": hidden_size // 4,
        "vocab_size": vocab_size,
        "rms_norm_eps": 1e-6,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": hidden_size // 4,
        "linear_value_head_dim": hidden_size // 4,
        "linear_conv_kernel_dim": 4,
        "tie_word_embeddings": not moe,
        "rope_parameters": {
            "type": "default",
            "mrope_section": [2, 2, 0],
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
        },
    }
    if moe:
        text_cfg.update(
            {
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": hidden_size,
                "shared_expert_intermediate_size": hidden_size,
            }
        )
    model = Qwen35Model(Qwen35ModelArgs(model_type="qwen3_5", text_config=text_cfg))
    if bf16:
        model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    return model


# ---------------------------------------------------------------------------
# 1. Static Checks, Pinned SHA-256, Pure-Python Statistics & Finiteness
# ---------------------------------------------------------------------------
class TestStaticPinnedAndStats(unittest.TestCase):
    def test_cpu_device_py_compile_and_pinned_files_untouched(self) -> None:
        self.assertEqual(mx.default_device(), mx.cpu)
        self.assertTrue(TARGET_SCRIPT.is_file(), f"Missing {TARGET_SCRIPT}")
        self.assertTrue(bool(py_compile.compile(str(TARGET_SCRIPT), doraise=True)))

        self.assertEqual(tuple(sorted(EXPECTED_PINNED_SHA256.keys())), tuple(sorted(PINNED_PYTHON_FILES)))
        for fname, expected_sha in EXPECTED_PINNED_SHA256.items():
            fpath = SRC_DIR / fname
            self.assertTrue(fpath.is_file(), f"Pinned file missing: {fpath}")
            got_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            self.assertEqual(got_sha, expected_sha, f"Pinned file modified: {fname}")

    def test_mcnemar_exact_paired_small_large_and_edge_cases(self) -> None:
        # Hand-computed exact binomial p-values: 2 * sum_{k=0}^{min(b,c)} C(b+c, k) / 2^(b+c)
        getcontext().prec = 60

        def ref_exact(b: int, c: int) -> float:
            n = b + c
            if n == 0 or 2 * min(b, c) >= n:
                return 1.0
            num = sum(math.comb(n, k) for k in range(min(b, c) + 1))
            return min(1.0, float(Decimal(2 * num) / (Decimal(2) ** n)))

        # Explicit hand-computed cases via full binary outcome arrays
        hand_cases = [
            # (n11, b=n10, c=n01, n00, expected_p)
            (10, 0, 0, 5, 1.0),
            (10, 0, 1, 5, 1.0),
            (10, 1, 0, 5, 1.0),
            (10, 1, 1, 5, 1.0),
            (20, 0, 5, 0, 2.0 / 32.0),
            (20, 0, 6, 0, 2.0 / 64.0),
            (50, 2, 10, 10, 2.0 * (1 + 12 + 66) / 4096.0),
            (50, 1, 15, 10, 2.0 * (1 + 16) / 65536.0),
            (50, 5, 5, 10, 1.0),
            (0, 0, 0, 0, 1.0),
        ]
        for n11, b, c, n00, exp_p in hand_cases:
            base_ok = [1] * n11 + [1] * b + [0] * c + [0] * n00
            arm_ok = [1] * n11 + [0] * b + [1] * c + [0] * n00
            res = p3.mcnemar_exact_paired(base_ok, arm_ok)
            self.assertEqual((res["n11"], res["n10"], res["n01"], res["n00"]), (n11, b, c, n00))
            self.assertEqual((res["b"], res["c"], res["discordant"]), (b, c, b + c))
            self.assertAlmostEqual(res["p_value"], exp_p, places=12)
            # Symmetry under swapping base_ok <-> arm_ok
            res_swap = p3.mcnemar_exact_paired(arm_ok, base_ok)
            self.assertAlmostEqual(res_swap["p_value"], res["p_value"], places=12)
            self.assertAlmostEqual(res_swap["delta_pp"], -res["delta_pp"], places=4)

        # Large discordant counts across the n_disc=1000 exact -> log-space lgamma boundary
        for b, c in ((450, 550), (499, 501), (450, 551), (480, 521), (0, 1001), (100, 1100), (950, 1050)):
            base_ok = [1] * b + [0] * c
            arm_ok = [0] * b + [1] * c
            res = p3.mcnemar_exact_paired(base_ok, arm_ok)
            ref = ref_exact(b, c)
            self.assertTrue(math.isfinite(res["p_value"]))
            rel_err = abs(res["p_value"] - ref) / max(ref, 1e-300)
            self.assertLess(rel_err, 1e-9, f"McNemar mismatch at b={b}, c={c}: {res['p_value']} vs {ref}")

        with self.assertRaises(ValueError):
            p3.mcnemar_exact_paired([1, 0], [1])

    def test_paired_bootstrap_ci_determinism_and_borderline_flag(self) -> None:
        base_ok = [1] * 160 + [0] * 40
        arm_ok = [1] * 160 + [1] * 12 + [0] * 28  # +6.0 pp, b=0, c=12 -> exact p < 0.001
        r1 = p3.paired_bootstrap_ci(base_ok, arm_ok, n_resamples=2000, seed=20261214)
        r2 = p3.paired_bootstrap_ci(base_ok, arm_ok, n_resamples=2000, seed=20261214)
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1["mean_delta_pp"], 6.0, places=4)
        self.assertLessEqual(r1["ci99_pp"][0], r1["ci95_pp"][0])
        self.assertLessEqual(r1["ci95_pp"][0], r1["mean_delta_pp"])
        self.assertLessEqual(r1["mean_delta_pp"], r1["ci95_pp"][1])
        self.assertLessEqual(r1["ci95_pp"][1], r1["ci99_pp"][1])
        self.assertGreater(r1["ci95_pp"][0], 0.0)
        self.assertLess(r1["p_value"], 0.01)

        # Identical arms -> 0 delta, p=1.0
        r_eq = p3.paired_bootstrap_ci(base_ok, base_ok, n_resamples=1000, seed=7)
        self.assertEqual(r_eq["mean_delta_pp"], 0.0)
        self.assertEqual(r_eq["p_value"], 1.0)
        self.assertEqual(r_eq["ci95_pp"], [0.0, 0.0])

        # Empty input & length mismatch
        r_empty = p3.paired_bootstrap_ci([], [], n_resamples=100, seed=7)
        self.assertEqual(r_empty["n"], 0)
        self.assertEqual(r_empty["p_value"], 1.0)
        with self.assertRaises(ValueError):
            p3.paired_bootstrap_ci([1, 0], [1])

        # paired_eval_stats borderline_expand_to_500 flag (b=0, c=6 -> p=0.03125 in [0.01, 0.05))
        b_recs = [{"ok": bool(x)} for x in ([1] * 10 + [0] * 6)]
        a_recs = [{"ok": True}] * 16
        st_border = p3.paired_eval_stats(b_recs, a_recs, n_resamples=500, seed=7)
        self.assertAlmostEqual(st_border["mcnemar"]["p_value"], 0.03125, places=12)
        self.assertTrue(st_border["borderline_expand_to_500"])

    def test_spearman_gini_accumulator_and_all_metrics_finite(self) -> None:
        # Exact enumeration for n <= 7
        sp_pos = p3.spearman_rank_corr([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0])
        self.assertEqual(sp_pos["method"], "exact_permutation")
        self.assertAlmostEqual(sp_pos["rho"], 1.0, places=6)
        self.assertAlmostEqual(sp_pos["p_value"], 2.0 / 24.0, places=12)

        sp_neg = p3.spearman_rank_corr([1.0, 2.0, 3.0, 4.0], [40.0, 30.0, 20.0, 10.0])
        self.assertAlmostEqual(sp_neg["rho"], -1.0, places=6)
        self.assertAlmostEqual(sp_neg["p_value"], 2.0 / 24.0, places=12)

        # Average tie handling & constant vector safety
        sp_tie = p3.spearman_rank_corr([1.0, 2.0, 2.0, 4.0], [1.0, 2.0, 2.0, 4.0])
        self.assertAlmostEqual(sp_tie["rho"], 1.0, places=6)
        sp_const = p3.spearman_rank_corr([5.0, 5.0, 5.0, 5.0], [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(sp_const["rho"], 0.0)
        self.assertEqual(sp_const["p_value"], 1.0)

        # MC determinism for n=10
        x10 = list(range(10))
        y10 = [0, 2, 1, 3, 5, 4, 6, 8, 7, 9]
        m1 = p3.spearman_rank_corr(x10, y10, n_perm=2000, seed=123)
        m2 = p3.spearman_rank_corr(x10, y10, n_perm=2000, seed=123)
        self.assertEqual(m1, m2)
        self.assertEqual(m1["method"], "mc_permutation")
        self.assertGreater(m1["rho"], 0.9)
        self.assertLess(m1["p_value"], 0.01)

        # Exact Gini + _GateDistributionAccumulator parity (including overflow > hist_max)
        self.assertAlmostEqual(p3.gini_coefficient(np.array([3.0, 3.0, 3.0, 3.0])), 0.0, places=6)
        self.assertAlmostEqual(p3.gini_coefficient(np.array([0.0, 0.0, 0.0, 1.0])), 0.75, places=6)

        rng = np.random.default_rng(77)
        samples = np.concatenate([rng.beta(0.4, 3.0, size=5000), np.array([6.5, 8.2, 12.0])]).astype(np.float32)
        acc = p3._GateDistributionAccumulator(hist_max=5.0)
        acc.update(samples[:2500])
        acc.update(samples[2500:])
        s = acc.summarize()
        self.assertAlmostEqual(s["mean"], float(np.mean(samples)), places=4)
        self.assertAlmostEqual(s["std"], float(np.std(samples)), places=4)
        self.assertAlmostEqual(s["frac_lt_01"], float(np.mean(samples < 0.1)), places=5)
        self.assertAlmostEqual(s["gini"], p3.gini_coefficient(samples), delta=0.01)

        # all_metrics_finite checks
        self.assertTrue(p3.all_metrics_finite({"a": [1, 2.5, {"b": "ok"}]}))
        self.assertFalse(p3.all_metrics_finite({"a": [1.0, float("nan")]}))
        self.assertFalse(p3.all_metrics_finite({"a": float("inf")}))
        self.assertFalse(p3.all_metrics_finite({"a": "-inf"}))
        self.assertFalse(p3.all_metrics_finite({"a": np.array([1.0, np.nan])}))
        self.assertFalse(p3.all_metrics_finite({"a": mx.array([1.0, float("inf")])}))


# ---------------------------------------------------------------------------
# 2. Exact Matched-Sparsity Masks & Qwen4 P3HookContext
# ---------------------------------------------------------------------------
class TestMatchedMasksAndQwen4Hooks(unittest.TestCase):
    def test_matched_random_mask_parity_determinism_independence_and_uniformity(self) -> None:
        C = 64
        k_zero = mx.array([[0, 1, 7, 16, 63, 64], [5, 12, 0, 32, 64, 3]], dtype=mx.int32)

        # 1. Parity across int, 1D mx.array, AND scalar 0-d mx.array pos_offset with B=2 (Bug #1 regression!)
        for pos_off in (0, 17, mx.array([0, 9], dtype=mx.int32), mx.array(5, dtype=mx.int32)):
            m1 = p3.make_matched_random_channel_mask(
                k_zero, C, seed=20261214, item_idx=3, layer_idx=7, call_step=2, pos_offset=pos_off
            )
            m2 = p3.make_matched_random_channel_mask(
                k_zero, C, seed=20261214, item_idx=3, layer_idx=7, call_step=2, pos_offset=pos_off
            )
            mx.eval(m1, m2)
            self.assertEqual(m1.shape, (2, 6, C))
            self.assertEqual(m1.dtype, mx.bool_)
            # Deterministic for same seed/coordinates
            self.assertTrue(mx.array_equal(m1, m2))
            # Exact per-token dropped count == k_zero
            counts = mx.sum(m1.astype(mx.int32), axis=-1)
            mx.eval(counts)
            self.assertTrue(mx.array_equal(counts, k_zero))

        # Different seed / layer / item / step -> distinct masks
        base_m = p3.make_matched_random_channel_mask(k_zero, C, seed=100, item_idx=0, layer_idx=0, call_step=0)
        diff_seed = p3.make_matched_random_channel_mask(k_zero, C, seed=101, item_idx=0, layer_idx=0, call_step=0)
        diff_layer = p3.make_matched_random_channel_mask(k_zero, C, seed=100, item_idx=0, layer_idx=1, call_step=0)
        diff_item = p3.make_matched_random_channel_mask(k_zero, C, seed=100, item_idx=1, layer_idx=0, call_step=0)
        mx.eval(base_m, diff_seed, diff_layer, diff_item)
        self.assertFalse(mx.array_equal(base_m, diff_seed))
        self.assertFalse(mx.array_equal(base_m, diff_layer))
        self.assertFalse(mx.array_equal(base_m, diff_item))

        # 2. Uniformity / zero channel bias across 400 independent tokens
        k_uni = mx.full((1, 400), 16, dtype=mx.int32)
        m_uni = p3.make_matched_random_channel_mask(k_uni, C, seed=4242, item_idx=0, layer_idx=3, call_step=0)
        mx.eval(m_uni)
        chan_rates = np.mean(np.array(m_uni[0], dtype=np.float64), axis=0)
        self.assertAlmostEqual(float(np.mean(chan_rates)), 0.25, places=6)
        self.assertLess(float(np.max(np.abs(chan_rates - 0.25))), 0.12)

    def test_pregate_mag_matched_and_top_frac_channel_masks(self) -> None:
        rng = np.random.default_rng(13)
        pre_np = rng.standard_normal((2, 4, 32)).astype(np.float32)
        k_np = np.array([[0, 5, 16, 32], [1, 8, 24, 31]], dtype=np.int32)
        drop = p3.make_pregate_mag_matched_channel_mask(mx.array(k_np), mx.array(pre_np))
        mx.eval(drop)
        drop_np = np.array(drop, dtype=bool)
        for b in range(2):
            for s in range(4):
                k = int(k_np[b, s])
                self.assertEqual(int(drop_np[b, s].sum()), k)
                if 0 < k < 32:
                    dropped_abs = np.abs(pre_np[b, s, drop_np[b, s]])
                    kept_abs = np.abs(pre_np[b, s, ~drop_np[b, s]])
                    self.assertLessEqual(float(dropped_abs.max()), float(kept_abs.min()) + 1e-6)

        # make_top_frac_channel_mask drops exact top round(C * top_frac) largest gates
        g_np = rng.uniform(0.0, 1.0, size=(1, 3, 40)).astype(np.float32)
        top_drop = p3.make_top_frac_channel_mask(mx.array(g_np), top_frac=0.05)  # round(40*0.05) = 2
        mx.eval(top_drop)
        td_np = np.array(top_drop, dtype=bool)
        for s in range(3):
            self.assertEqual(int(td_np[0, s].sum()), 2)
            self.assertGreaterEqual(float(g_np[0, s, td_np[0, s]].min()), float(g_np[0, s, ~td_np[0, s]].max()) - 1e-6)

    def test_qwen4_hook_reversibility_normal_exception_and_partial_enter(self) -> None:
        model = _make_tiny_qwen4(num_hidden_layers=4, hidden_size=64, vocab_size=128, quantize_4bit=True, seed=31)
        ids = mx.array([[3, 7, 11, 15, 19, 23]], dtype=mx.int32)
        base_logits = model(ids, cache=None)
        mx.eval(base_logits)

        ple_mod = model.model.layers[1].ple
        orig_emb = ple_mod.ple_embedding
        orig_calls = {
            type(model.model): type(model.model).__call__,
            type(model.model.layers[0]): type(model.model.layers[0]).__call__,
            type(model.model.layers[3].self_attn): type(model.model.layers[3].self_attn).__call__,
            type(model.model.layers[0].linear_attn.norm): type(model.model.layers[0].linear_attn.norm).__call__,
            type(model.model.layers[3].self_attn.q_proj): type(model.model.layers[3].self_attn.q_proj).__call__,
            type(ple_mod): type(ple_mod).__call__,
        }

        emp = p3.compute_empirical_ple_mean(model, [3, 7, 11, 15, 19, 23])

        # 1. Normal exit across combined hooks
        cfg_combo = {
            "qsa_rand_matched_thresh": 0.1,
            "deltanet_rand_matched_thresh": 0.1,
            "ple_zero_table_mode": "ple_4kb_mean",
            "ple_mean_vec": emp["mean_vec"],
            "ple_pos01_mode": "ple_pos01_zero",
            "capture_stream_spikes": True,
            "passive_gate_census": True,
        }
        with p3.P3HookContext(model, cfg_combo) as ctx:
            out_hooked = model(ids, cache=None)
            mx.eval(out_hooked)
            self.assertFalse(mx.array_equal(out_hooked, base_logits))
            # Regression for Bug #2: reset_telemetry() inside active passive_gate_census must NOT KeyError!
            ctx.reset_telemetry()
            out_hooked2 = model(ids, cache=None)
            mx.eval(out_hooked2)
            census = ctx.summarize_passive_census()
            self.assertEqual(len(census), 4)

        self.assertIs(ple_mod.ple_embedding, orig_emb)
        for cls, fn in orig_calls.items():
            self.assertIs(cls.__call__, fn, f"{cls.__name__}.__call__ not restored after normal exit")
        after_logits = model(ids, cache=None)
        mx.eval(after_logits)
        self.assertTrue(mx.array_equal(after_logits, base_logits))

        # 2. Exception inside context body
        with self.assertRaises(RuntimeError):
            with p3.P3HookContext(model, cfg_combo):
                mx.eval(model(ids, cache=None))
                raise RuntimeError("Forced failure inside P3HookContext")

        self.assertIs(ple_mod.ple_embedding, orig_emb)
        for cls, fn in orig_calls.items():
            self.assertIs(cls.__call__, fn, f"{cls.__name__}.__call__ not restored after exception")
        after_exc = model(ids, cache=None)
        mx.eval(after_exc)
        self.assertTrue(mx.array_equal(after_exc, base_logits))

        # 3. Partial __enter__ failure (conflicting QSA modes AFTER PLE swap) must still unwind cleanly
        bad_cfg = {
            "ple_zero_table_mode": "ple_4kb_mean",
            "ple_mean_vec": emp["mean_vec"],
            "qsa_gate_threshold": 0.1,
            "qsa_rand_matched_thresh": 0.1,
        }
        with self.assertRaises(ValueError):
            with p3.P3HookContext(model, bad_cfg):
                pass
        self.assertIs(ple_mod.ple_embedding, orig_emb)
        for cls, fn in orig_calls.items():
            self.assertIs(cls.__call__, fn)
        after_bad = model(ids, cache=None)
        mx.eval(after_bad)
        self.assertTrue(mx.array_equal(after_bad, base_logits))

    def test_qwen4_channel_denoising_parity_controls_and_l31_sniper_mask(self) -> None:
        model = _make_tiny_qwen4(num_hidden_layers=8, hidden_size=64, vocab_size=128, seed=41)
        # Scale QSA q_proj and DN in_proj_z so gates span well below & above 0.1
        for layer in model.model.layers:
            if layer.layer_type == "full_attention":
                layer.self_attn.q_proj.weight = layer.self_attn.q_proj.weight * 4.0
            else:
                layer.linear_attn.in_proj_z.weight = layer.linear_attn.in_proj_z.weight * 4.0
        mx.eval(model.parameters())

        ids = mx.array([[3, 8, 13, 18, 23, 28]], dtype=mx.int32)
        base_logits = model(ids, cache=None)
        mx.eval(base_logits)

        # 1. thresh=0.0 matches baseline bit-exactly; passive_gate_census is bit-exact
        with p3.P3HookContext(model, {"qsa_gate_threshold": 0.0, "deltanet_z_threshold": 0.0}):
            out_z0 = model(ids, cache=None)
            mx.eval(out_z0)
        self.assertTrue(mx.array_equal(out_z0, base_logits))

        with p3.P3HookContext(model, {"passive_gate_census": True}) as c_ctx:
            out_cen = model(ids, cache=None)
            mx.eval(out_cen)
            census = c_ctx.summarize_passive_census()
        self.assertTrue(mx.array_equal(out_cen, base_logits))
        self.assertEqual(len(census), 8)
        for l_str, rec in census.items():
            for k in ("gate_mean", "frac_lt_01", "p99_over_mean", "std_over_mean", "gini", "block_influence", "attn_delta_ratio"):
                self.assertIn(k, rec, f"Missing {k} on layer {l_str}")
                self.assertTrue(math.isfinite(float(rec[k])))

        # 2. Exact per-token matched-sparsity random parity on QSA & DeltaNet + gate-location independence
        for cfg, key in (
            ({"qsa_rand_matched_thresh": 0.1, "seed": 999}, "qsa"),
            ({"deltanet_rand_matched_thresh": 0.1, "seed": 999}, "deltanet"),
            ({"qsa_pregate_mag_matched_thresh": 0.1}, "qsa"),
            ({"deltanet_pregate_mag_matched_thresh": 0.1}, "deltanet"),
        ):
            with p3.P3HookContext(model, cfg) as ctx1:
                o1 = model(ids, cache=None)
                mx.eval(o1)
                tel1 = ctx1.get_mask_telemetry()[key]
            with p3.P3HookContext(model, cfg) as ctx2:
                o2 = model(ids, cache=None)
                mx.eval(o2)
                tel2 = ctx2.get_mask_telemetry()[key]

            self.assertTrue(mx.array_equal(o1, o2), f"Non-deterministic output for {cfg}")
            self.assertEqual(tel1["overall"]["per_token_mismatch_count"], 0)
            self.assertEqual(tel1["overall"]["dropped_count"], tel1["overall"]["real_lt_thresh_count"])
            self.assertGreater(tel1["overall"]["real_lt_thresh_count"], 0)
            if "rand" in tel1["overall"]["mode"]:
                self.assertEqual(tel1["overall"]["dropped_rand_count"], tel1["overall"]["real_lt_thresh_count"])
                self.assertEqual(tel1["overall"]["dropped_rand_frac"], tel1["overall"]["real_lt_thresh_frac"])
            for l_k, l_rec in tel1["per_layer"].items():
                self.assertEqual(l_rec["per_token_mismatch_count"], 0, f"Per-token mismatch on layer {l_k}")
                self.assertEqual(l_rec["dropped_count"], l_rec["real_lt_thresh_count"])

        # 3. Direct gate-location independence check on QSA layer 3
        sa3 = model.model.layers[3].self_attn
        x_probe = mx.random.normal((1, 4, 64))
        mx.eval(x_probe)
        # Flip sign on half of gate channels by permuting two output heads in q_proj? Instead verify directly via hook:
        # two calls with same seed & same k_zero drop identical channels regardless of which gates were < 0.1.
        k_same = mx.array([[5, 11, 0, 17]], dtype=mx.int32)
        m_a = p3.make_matched_random_channel_mask(k_same, 64, seed=77, item_idx=0, layer_idx=3, call_step=0, pos_offset=0)
        m_b = p3.make_matched_random_channel_mask(k_same, 64, seed=77, item_idx=0, layer_idx=3, call_step=0, pos_offset=0)
        mx.eval(m_a, m_b)
        self.assertTrue(mx.array_equal(m_a, m_b))

        # 4. Single-layer top-5% sniper ablation on QSA layer 7 only (layer 3 untouched)
        with p3.P3HookContext(model, {"qsa_drop_top_frac": 0.05, "qsa_gate_layers": [7]}) as s_ctx:
            out_top5 = model(ids, cache=None)
            mx.eval(out_top5)
            tel_top5 = s_ctx.get_mask_telemetry()["qsa"]
        self.assertEqual(list(tel_top5["per_layer"].keys()), ["7"])
        self.assertEqual(tel_top5["overall"]["per_token_mismatch_count"], 0)
        # C=64, round(64*0.05)=3 channels per token x 6 tokens = 18
        self.assertEqual(tel_top5["overall"]["dropped_count"], 18)

    def test_qsa_drop_rand_frac_exact_parity_isolation_and_wiring(self) -> None:
        model = _make_tiny_qwen4(
            num_hidden_layers=8, hidden_size=64, vocab_size=128, ple_layer_ids=[2], seed=41
        )
        ids = mx.array([[3, 7, 11, 15, 19, 23]], dtype=mx.int32)
        base_logits = model(ids, cache=None)
        mx.eval(base_logits)

        # 1. Direct helper parity vs make_top_frac_channel_mask + gate-value independence + edge cases
        g_a = mx.random.uniform(shape=(2, 5, 64))
        g_b = 1.0 - g_a  # completely inverted gate values
        mx.eval(g_a, g_b)
        m_top = p3.make_top_frac_channel_mask(g_a, 0.05)
        m_rand_a = p3.make_rand_frac_channel_mask(g_a, 0.05, seed=20261214, layer_idx=31)
        m_rand_b = p3.make_rand_frac_channel_mask(g_b, 0.05, seed=20261214, layer_idx=31)
        m_rand_other = p3.make_rand_frac_channel_mask(g_a, 0.05, seed=999, layer_idx=31)
        m_zero = p3.make_rand_frac_channel_mask(g_a, 0.0, seed=20261214, layer_idx=31)
        m_all = p3.make_rand_frac_channel_mask(g_a, 1.0, seed=20261214, layer_idx=31)
        mx.eval(m_top, m_rand_a, m_rand_b, m_rand_other, m_zero, m_all)

        self.assertTrue(mx.array_equal(mx.sum(m_rand_a.astype(mx.int32), axis=-1), mx.sum(m_top.astype(mx.int32), axis=-1)))
        self.assertTrue(mx.array_equal(m_rand_a, m_rand_b), "Random-frac mask must not depend on gate values")
        self.assertFalse(mx.array_equal(m_rand_a, m_rand_other), "Different seeds must produce distinct masks")
        self.assertFalse(mx.array_equal(m_rand_a, m_top), "Random-5% mask should differ from top-5% mask")
        self.assertFalse(mx.array_equal(m_rand_a[0, 0], m_rand_a[0, 1]), "Different token positions must draw distinct masks")
        m_rand_item1 = p3.make_rand_frac_channel_mask(g_a, 0.05, seed=20261214, item_idx=1, layer_idx=31)
        mx.eval(m_rand_item1)
        self.assertFalse(mx.array_equal(m_rand_a, m_rand_item1), "Different item_idx must draw distinct masks")
        self.assertEqual(int(mx.sum(m_zero.astype(mx.int32)).item()), 0)
        self.assertEqual(int(mx.sum(m_all.astype(mx.int32)).item()), 2 * 5 * 64)

        # 2. Live P3HookContext on single QSA layer 7: exact count, determinism, isolation, S=1 cached decode, reversibility
        cfg = {"qsa_drop_rand_frac": 0.05, "qsa_gate_layers": [7], "seed": 20261214}
        with p3.P3HookContext(model, cfg) as r_ctx1:
            out_r1 = model(ids, cache=None)
            mx.eval(out_r1)
            tel_r1 = r_ctx1.get_mask_telemetry()["qsa"]
        with p3.P3HookContext(model, cfg) as r_ctx2:
            out_r2 = model(ids, cache=None)
            mx.eval(out_r2)
            tel_r2 = r_ctx2.get_mask_telemetry()["qsa"]
        with p3.P3HookContext(model, cfg) as r_ctx_dec:
            cache = model.make_cache()
            _ = model(ids[:, :4], cache=cache)
            _ = model(ids[:, 4:5], cache=cache)
            out_dec = model(ids[:, 5:6], cache=cache)
            mx.eval(out_dec)
            tel_dec = r_ctx_dec.get_mask_telemetry()["qsa"]
        self.assertEqual(tel_dec["overall"]["per_token_mismatch_count"], 0)
        self.assertEqual(tel_dec["overall"]["dropped_count"], 18)
        self.assertEqual(tel_dec["overall"]["dropped_rand_count"], 18)

        self.assertTrue(mx.array_equal(out_r1, out_r2), "Non-deterministic qsa_drop_rand_frac output")
        self.assertEqual(tel_r1, tel_r2)
        self.assertEqual(list(tel_r1["per_layer"].keys()), ["7"])
        self.assertEqual(tel_r1["overall"]["mode"], "qsa_drop_rand_frac")
        self.assertEqual(tel_r1["overall"]["per_token_mismatch_count"], 0)
        self.assertEqual(tel_r1["overall"]["dropped_count"], 18)
        self.assertEqual(tel_r1["overall"]["dropped_rand_count"], 18)
        self.assertEqual(tel_r1["overall"]["dropped_frac"], tel_r1["overall"]["dropped_rand_frac"])

        # Reversibility check after exiting context
        restored_logits = model(ids, cache=None)
        mx.eval(restored_logits)
        self.assertTrue(mx.array_equal(restored_logits, base_logits))

        # 3. Mutual exclusion guard between drop_top_frac and drop_rand_frac
        with self.assertRaises(ValueError):
            with p3.P3HookContext(
                model, {"qsa_drop_top_frac": 0.05, "qsa_drop_rand_frac": 0.05, "qsa_gate_layers": [7]}
            ):
                pass

        # 4. Wiring check in run_qwen4_c1_section and run_qwen4_arc_section
        import inspect
        c1_src = inspect.getsource(p3.run_qwen4_c1_section)
        arc_src = inspect.getsource(p3.run_qwen4_arc_section)
        for src_txt in (c1_src, arc_src):
            self.assertIn('"qsa_L31_drop_rand5pct"', src_txt)
            self.assertIn('"qsa_drop_rand_frac": 0.05', src_txt)
            self.assertIn('"qsa_L31_drop_top5pct_vs_qsa_L31_drop_rand5pct"', src_txt)


# ---------------------------------------------------------------------------
# 3. 4 KB PLE Controls, Algebraic Theorem, pos=0/1 Isolation & Spikes
# ---------------------------------------------------------------------------
class TestPLEControlsAndPos01Isolation(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _make_tiny_qwen4(
            num_hidden_layers=4, hidden_size=64, vocab_size=128, ple_layer_ids=[2], seed=53
        )
        self.ple = self.model.model.layers[1].ple
        self.tok = _make_tiny_tokenizer(vocab_size=128)

    def test_ple_4kb_mean_table_mean_and_rms_matched_random_bytes_rms_and_generate(self) -> None:
        eng0 = [3, 7, 11, 15, 19, 23, 27, 31]
        emp = p3.compute_empirical_ple_mean(self.model, eng0)
        df = p3.compute_data_free_ple_table_mean(self.model, n_samples_per_head=64, seed=20261214)

        self.assertEqual(emp["table_bytes"], 64 * 2)  # embed_dim * 2 bytes in bf16
        self.assertEqual(df["table_bytes"], 64 * 2)
        cos_val = p3.vector_cosine(emp["mean_vec"], df["mean_vec"])
        self.assertTrue(-1.0 <= cos_val <= 1.0)

        # Verify 4,096 B at production embed_dim=2048 AND exact RMS match <= 1e-4 on BOTH d=64 and d=2048!
        for embed_dim, target_rms in ((64, emp["mean_vec_rms"]), (64, 0.254), (2048, 0.0687)):
            with p3.P3HookContext(
                self.model,
                {
                    "ple_zero_table_mode": "ple_4kb_rand_norm_matched",
                    "ple_target_rms": target_rms,
                    "ple_embed_dim": embed_dim,
                    "ple_seed": 20261214,
                },
            ) as ctx:
                self.assertEqual(ctx.active_ple_table_bytes, embed_dim * 2)
                if embed_dim == 2048:
                    self.assertEqual(ctx.active_ple_table_bytes, 4096)
                self.assertIsNotNone(ctx.active_ple_actual_rms)
                self.assertLessEqual(
                    abs(ctx.active_ple_actual_rms - target_rms),
                    1e-4,
                    f"RMS mismatch for d={embed_dim}, target={target_rms}: got {ctx.active_ple_actual_rms}",
                )

        # Verify MmapNGramEmbedding path of compute_data_free_ple_table_mean on real temporary safetensors shard
        orig_ngram = self.ple.ple_embedding
        with tempfile.TemporaryDirectory() as td:
            tensors = {}
            prefix = "model.layers.1.ple.ple_embedding.ngram_embedding."
            for h, tbl in enumerate(orig_ngram.ngram_embedding):
                # Pad width to 64 for 4-bit g=64 quantization if needed, or quantize with group_size=8?
                # MLX supports group_size=32, 64, 128; here head_dim=8 so test with a d=256 (head_dim=32) tiny model!
                pass
            m_mmap = _make_tiny_qwen4(
                num_hidden_layers=2, hidden_size=256, vocab_size=64, ple_layer_ids=[2], seed=61
            )
            ng = m_mmap.model.layers[1].ple.ple_embedding
            for h, tbl in enumerate(ng.ngram_embedding):
                w_bf16 = tbl.weight.astype(mx.bfloat16)
                wq, sq, bq = mx.quantize(w_bf16, group_size=32, bits=4, mode="affine")
                mx.eval(wq, sq, bq)
                tensors[f"{prefix}{h}.weight"] = wq
                tensors[f"{prefix}{h}.scales"] = sq.astype(mx.bfloat16)
                tensors[f"{prefix}{h}.biases"] = bq.astype(mx.bfloat16)
            mx.save_safetensors(str(Path(td) / "model-00001-of-00001.safetensors"), tensors)
            catalog = build_tensor_catalog(Path(td))
            mmap_emb = MmapNGramEmbedding(ng, catalog, prefix=prefix, group_size=32, bits=4, mode="affine")
            try:
                m_mmap.model.layers[1].ple.ple_embedding = mmap_emb
                df_mmap = p3.compute_data_free_ple_table_mean(m_mmap, n_samples_per_head=100, seed=11)
                self.assertEqual(df_mmap["embed_dim"], 256)
                self.assertEqual(df_mmap["table_bytes"], 512)
                self.assertGreater(df_mmap["mean_vec_rms"], 0.0)
            finally:
                mmap_emb.close()

        # Verify prefill vs multi-step cached decode + real `generate(..., prefill_step_size=4)` for all 3 4KB modes
        for cfg in (
            {"ple_zero_table_mode": "ple_4kb_mean", "ple_mean_vec": emp["mean_vec"]},
            {"ple_zero_table_mode": "ple_4kb_table_mean", "ple_mean_vec": df["mean_vec"]},
            {
                "ple_zero_table_mode": "ple_4kb_rand_norm_matched",
                "ple_target_rms": emp["mean_vec_rms"],
                "ple_embed_dim": 64,
                "ple_seed": 20261214,
            },
        ):
            with p3.P3HookContext(self.model, cfg) as ctx:
                # 1. Step-by-step cache[3] & prefill parity on PLE layer
                ids_seq = mx.array([eng0[:6]], dtype=mx.int32)
                h_seq = mx.random.normal((1, 6, self.ple.hc * self.ple.d)).astype(mx.bfloat16)
                mx.eval(h_seq)
                out_prefill = self.ple(h_seq, ids_seq, cache=None)
                mx.eval(out_prefill)

                c_dec = ArraysCache(4)
                step_outs = []
                for t in range(6):
                    ot = self.ple(h_seq[:, t : t + 1, :], ids_seq[:, t : t + 1], cache=c_dec)
                    mx.eval(ot, c_dec[2], c_dec[3])
                    step_outs.append(ot)
                out_dec = mx.concatenate(step_outs, axis=1)
                mx.eval(out_dec)
                max_diff = float(mx.max(mx.abs(out_dec.astype(mx.float32) - out_prefill.astype(mx.float32))).item())
                self.assertLess(max_diff, 1e-2)

                # 2. Full multi-step autoregressive generate with multi-chunk prefill
                gen_out = generate(
                    self.model,
                    self.tok,
                    prompt="one two three four five six seven eight nine ten",
                    max_tokens=4,
                    verbose=False,
                    sampler=None,
                    prefill_step_size=4,
                )
                self.assertIsInstance(gen_out, str)
                self.assertGreater(len(gen_out), 0)

    def test_ple_gate_respecting_norm_algebraic_theorem_control(self) -> None:
        ids = mx.array([[5, 9, 13, 21]], dtype=mx.int32)
        emb = self.ple.ple_embedding(ids, None)
        key = self.ple.norm_key(self.ple.key_proj(emb))
        # Anti-aligned hidden forces tiny gate_sig (~1e-3..1e-4)
        hidden_anti = -key * 10.0
        mx.eval(hidden_anti)

        with p3.P3HookContext(self.model, {"ple_mode": "baseline", "ple_capture": True}) as ctx_base:
            out_base = self.ple(hidden_anti, ids, cache=None)
            mx.eval(out_base)
            tel_base = ctx_base.summarize_ple_telemetry()

        with p3.P3HookContext(
            self.model, {"ple_mode": "ple_gate_respecting_norm", "ple_capture": True}
        ) as ctx_gr:
            out_gr = self.ple(hidden_anti, ids, cache=None)
            mx.eval(out_gr)
            tel_gr = ctx_gr.summarize_ple_telemetry()

        # Verify exact manual formula: gated + _short_conv(gate_sig * norm_conv(value_tiled))
        key_r = self.ple.norm_key(self.ple.key_proj(emb)).reshape(1, 4, self.ple.hc, self.ple.d)
        val = self.ple.value_proj(emb)
        q_r = self.ple.norm_query(hidden_anti).reshape(1, 4, self.ple.hc, self.ple.d)
        g = (key_r * q_r).sum(axis=-1, keepdims=True) / math.sqrt(self.ple.d)
        g = mx.sqrt(mx.maximum(mx.abs(g), 1e-6)) * mx.sign(g)
        gs = mx.sigmoid(g)
        gated = (gs * val[..., None, :]).reshape(1, 4, -1)
        val_tiled = mx.broadcast_to(val[..., None, :], (1, 4, self.ple.hc, self.ple.d)).reshape(1, 4, -1)
        conv_in = (gs * self.ple.norm_conv(val_tiled).reshape(1, 4, self.ple.hc, self.ple.d)).reshape(1, 4, -1)
        manual_gr = gated + self.ple._short_conv(conv_in, None)
        mx.eval(manual_gr)
        self.assertTrue(mx.allclose(out_gr, manual_gr, atol=1e-5))

        # Baseline norm_conv cancels tiny gate_sig (conv_norm >> gated_norm); gate-respecting scales conv by gate_sig (~0.056 -> >10x drop!)
        self.assertGreater(tel_base["conv_norm"], tel_base["gated_norm"] * 5.0)
        self.assertLess(tel_gr["conv_norm"], tel_base["conv_norm"] * 0.1)

    def test_ple_pos01_ablation_bit_exact_isolation_prefill_decode_and_pos2_ppl(self) -> None:
        ids = mx.array([[3, 7, 11, 15, 19, 23, 27, 31]], dtype=mx.int32)
        hidden = mx.random.normal((1, 8, self.ple.hc * self.ple.d))
        mx.eval(hidden)

        # 1. Prefill (cache=None): ple_out[:, :2] == 0, ple_out[:, 2:] is 100% BIT-EXACT untouched!
        base_ple_out = self.ple(hidden, ids, cache=None)
        mx.eval(base_ple_out)
        with p3.P3HookContext(self.model, {"ple_pos01_mode": "ple_pos01_zero"}) as ctx_z:
            zero_ple_out = self.ple(hidden, ids, cache=None)
            mx.eval(zero_ple_out)
            self.assertEqual(ctx_z.pos01_telemetry["ablated_positions"], 2)
            self.assertEqual(ctx_z.pos01_telemetry["untouched_positions"], 6)
        self.assertTrue(mx.array_equal(zero_ple_out[:, :2, :], mx.zeros_like(zero_ple_out[:, :2, :])))
        self.assertTrue(mx.array_equal(zero_ple_out[:, 2:, :], base_ple_out[:, 2:, :]))

        # 2. Step-by-step cached decode (S=1 with ArraysCache(4)): pos 0,1 zeroed; pos >= 2 BIT-EXACT!
        c_base = ArraysCache(4)
        base_steps = []
        for t in range(6):
            o = self.ple(hidden[:, t : t + 1, :], ids[:, t : t + 1], cache=c_base)
            mx.eval(o, c_base[2], c_base[3])
            base_steps.append(o)

        c_zero = ArraysCache(4)
        zero_steps = []
        with p3.P3HookContext(self.model, {"ple_pos01_mode": "ple_pos01_zero"}) as ctx_zd:
            for t in range(6):
                o = self.ple(hidden[:, t : t + 1, :], ids[:, t : t + 1], cache=c_zero)
                mx.eval(o, c_zero[2], c_zero[3])
                zero_steps.append(o)
            self.assertEqual(ctx_zd.pos01_telemetry["ablated_positions"], 2)
            self.assertEqual(ctx_zd.pos01_telemetry["untouched_positions"], 4)
        for t in (0, 1):
            self.assertTrue(mx.array_equal(zero_steps[t], mx.zeros_like(zero_steps[t])))
        for t in (2, 3, 4, 5):
            self.assertTrue(mx.array_equal(zero_steps[t], base_steps[t]), f"Decode step pos={t} not bit-exact!")

        # 3. Full model multi-step cached decode starting at 1-token prompt (tracks backbone kv_cache.offset!)
        full_cache = self.model.make_cache()
        captured_ple_outs: list[mx.array] = []
        with p3.P3HookContext(self.model, {"ple_pos01_mode": "ple_pos01_zero"}) as ctx_fm:
            # Spy on PLE output by wrapping via _chain_module_hook
            def _spy_ple(self_ple, orig_call, h, tok_ids, cache=None, *, mask=None):
                out = orig_call(self_ple, h, tok_ids, cache, mask=mask)
                mx.eval(out)
                captured_ple_outs.append(out)
                return out

            ctx_fm._chain_module_hook(self.ple, _spy_ple)
            for t in range(5):
                logits_t = self.model(ids[:, t : t + 1], cache=full_cache)
                mx.eval(logits_t)
            self.assertEqual(ctx_fm.pos01_telemetry["ablated_positions"], 2)
            self.assertEqual(ctx_fm.pos01_telemetry["untouched_positions"], 3)
        self.assertTrue(mx.array_equal(captured_ple_outs[0], mx.zeros_like(captured_ple_outs[0])))
        self.assertTrue(mx.array_equal(captured_ple_outs[1], mx.zeros_like(captured_ple_outs[1])))
        self.assertGreater(float(mx.max(mx.abs(captured_ple_outs[2])).item()), 0.0)
        self.assertGreater(float(mx.max(mx.abs(captured_ple_outs[3])).item()), 0.0)

        # 4. ple_pos01_cap_gate caps pos=0,1 gates <= 0.05 while leaving pos >= 2 gates untouched
        emb_p = self.ple.ple_embedding(ids, None)
        key_p = self.ple.norm_key(self.ple.key_proj(emb_p))
        hidden_aligned = key_p * 10.0  # forces gate_sig near 1.0 (> 0.05) everywhere
        mx.eval(hidden_aligned)
        with p3.P3HookContext(
            self.model, {"ple_pos01_mode": "ple_pos01_cap_gate", "ple_pos01_gate_cap": 0.05}
        ) as ctx_cap:
            out_cap = self.ple(hidden_aligned, ids, cache=None)
            mx.eval(out_cap)
            cap_tel = ctx_cap.summarize_pos01_telemetry()
        self.assertGreater(cap_tel["pos01_gate_before_mean"], 0.5)
        self.assertLessEqual(cap_tel["pos01_gate_after_mean"], 0.050001)

        # 5. eval_domains_ppl_with_pos2 exact parity vs NumPy reference + spike telemetry + PrefillPLECache safety
        chunks = {
            "english": [[3, 7, 11, 15, 19, 23, 27, 31]],
            "math": [[4, 8, 12, 16, 20, 24, 28, 32]],
            "python": [[5, 9, 13, 17, 21, 25, 29, 33]],
        }
        with p3.P3HookContext(self.model, {"capture_stream_spikes": True}) as ctx_sp:
            ppl_res = p3.eval_domains_ppl_with_pos2(self.model, chunks, hook_ctx=ctx_sp, verbose=False)
            spikes = ctx_sp.summarize_stream_spikes()

        # Verify exact math chunk full, pos>=2, and pos01 NLLs against independent NumPy
        ch_m = chunks["math"][0]
        logits_m = self.model(mx.array([ch_m], dtype=mx.int32), cache=None)[:, :-1, :].astype(mx.float32)
        mx.eval(logits_m)
        lm_np = np.array(logits_m[0], dtype=np.float64)
        tgt_np = np.array(ch_m[1:], dtype=np.int64)
        lse = np.log(np.sum(np.exp(lm_np - np.max(lm_np, axis=-1, keepdims=True)), axis=-1)) + np.max(lm_np, axis=-1)
        nll_vec = lse - lm_np[np.arange(len(tgt_np)), tgt_np]

        self.assertEqual(ppl_res["math"]["tokens_evaluated"], 7)
        self.assertEqual(ppl_res["math"]["pos_ge_2_tokens"], 5)
        self.assertEqual(ppl_res["math"]["pos01_tokens"], 2)
        self.assertAlmostEqual(ppl_res["math"]["mean_nll"], float(np.mean(nll_vec)), delta=2e-4)
        self.assertAlmostEqual(ppl_res["math"]["pos_ge_2_mean_nll"], float(np.mean(nll_vec[2:])), delta=2e-4)
        self.assertAlmostEqual(ppl_res["math"]["pos01_mean_nll"], float(np.mean(nll_vec[:2])), delta=2e-4)
        self.assertAlmostEqual(ppl_res["math"]["pos_ge_2_ppl"], math.exp(float(np.mean(nll_vec[2:]))), delta=2e-2)

        # Verify spike target probes captured Math (c0, pos1, s2) and Python (c0, pos0, s0) for all 4 layers
        self.assertEqual(len(spikes["target_probes"]["math_c0_pos1_s2"]["per_layer"]), 4)
        self.assertEqual(len(spikes["target_probes"]["python_c0_pos0_s0"]["per_layer"]), 4)
        self.assertIn("math", spikes["per_domain"])
        self.assertIn("python", spikes["per_domain"])

        # Verify PrefillPLECache is safely ignored when ple_zero_table_mode replaces ple_embedding
        fake_cache = PrefillPLECache()
        ids_e = mx.array([chunks["english"][0]], dtype=mx.int32)
        key_e = np.ascontiguousarray(np.array(ids_e, dtype=np.int32)).tobytes()
        fake_cache._cache[key_e] = np.zeros((1, 8, 64), dtype=np.uint16)  # poison cache!
        emp = p3.compute_empirical_ple_mean(self.model, chunks["english"][0])
        with p3.P3HookContext(
            self.model, {"ple_zero_table_mode": "ple_4kb_mean", "ple_mean_vec": emp["mean_vec"]}
        ) as ctx_a:
            p_with_poison = p3.eval_domains_ppl_with_pos2(
                self.model, chunks, hook_ctx=ctx_a, domains=("english",), ple_cache=fake_cache, verbose=False
            )
        with p3.P3HookContext(
            self.model, {"ple_zero_table_mode": "ple_4kb_mean", "ple_mean_vec": emp["mean_vec"]}
        ) as ctx_b:
            p_no_cache = p3.eval_domains_ppl_with_pos2(
                self.model, chunks, hook_ctx=ctx_b, domains=("english",), ple_cache=None, verbose=False
            )
        self.assertEqual(p_with_poison["english"]["ppl"], p_no_cache["english"]["ppl"])

        # Regression for Bug #5: domain-distinct item_idx gives independent random masks across domains
        seen_item_ids: list[int] = []
        with p3.P3HookContext(self.model, {"qsa_rand_matched_thresh": 0.1}) as ctx_dom:
            orig_reset = ctx_dom.reset_state

            def _track_reset(*, item_idx: int = 0):
                seen_item_ids.append(int(item_idx))
                return orig_reset(item_idx=item_idx)

            ctx_dom.reset_state = _track_reset  # type: ignore[method-assign]
            p3.eval_domains_ppl_with_pos2(self.model, chunks, hook_ctx=ctx_dom, verbose=False)
            self.assertEqual(seen_item_ids, [0, 1000, 2000], f"Domains collided on item_idx: {seen_item_ids}")


# ---------------------------------------------------------------------------
# 4. NIAH Builder & Grader + ARC-Challenge Zero-Decode Log-Likelihood
# ---------------------------------------------------------------------------
class TestNIAHAndARCChallenge(unittest.TestCase):
    def test_niah_builder_depths_distractor_non_repeating_and_token_lengths(self) -> None:
        tok = _make_tiny_tokenizer(vocab_size=128)
        trials = p3.build_niah_trials(
            tok,
            lengths=(256, 512),
            depths=(0.1, 0.3, 0.5, 0.7, 0.9),
            trials_per_len=10,
            distractor_frac=0.5,
            seed=20261214,
        )
        self.assertEqual(len(trials), 20)
        self.assertEqual(sum(1 for t in trials if t["trial_type"] == "single_key"), 10)
        self.assertEqual(sum(1 for t in trials if t["trial_type"] == "two_key_distractor"), 10)

        # Determinism check
        trials_dup = p3.build_niah_trials(
            tok,
            lengths=(256, 512),
            depths=(0.1, 0.3, 0.5, 0.7, 0.9),
            trials_per_len=10,
            distractor_frac=0.5,
            seed=20261214,
        )
        self.assertEqual(trials, trials_dup)

        seen_passkeys: set[str] = set()
        for tr in trials:
            self.assertLessEqual(abs(tr["actual_tokens"] - tr["target_len"]), 32)
            self.assertLessEqual(abs(tr["actual_depth"] - tr["target_depth"]), 0.08)
            self.assertEqual(tr["filler_sentences_count"], tr["unique_filler_sentences"])
            self.assertIn(tr["passkey"], tr["prompt"])
            self.assertNotIn(tr["passkey"], seen_passkeys)
            seen_passkeys.add(tr["passkey"])
            found_5d = re.findall(r"(?<!\d)\d{5}(?!\d)", tr["prompt"])
            if tr["trial_type"] == "single_key":
                self.assertEqual(found_5d, [tr["passkey"]])
            else:
                self.assertIsNotNone(tr["distractor_passkey"])
                self.assertNotEqual(tr["distractor_passkey"], tr["passkey"])
                self.assertEqual(set(found_5d), {tr["passkey"], tr["distractor_passkey"]})
                self.assertEqual(len(found_5d), 2)

        # Also check real local Qwen4 tokenizer on 1k/4k/8k if snapshot exists locally (CPU-only, no weights loaded!)
        try:
            from mlx_lm.tokenizer_utils import load as load_tokenizer

            snap = p3.resolve_local_snapshot(p3.REPO_ID)
            real_tok = load_tokenizer(snap)
        except Exception:
            real_tok = None

        if real_tok is not None:
            real_trials = p3.build_niah_trials(
                real_tok,
                lengths=(1024, 4096, 8192),
                depths=(0.1, 0.3, 0.5, 0.7, 0.9),
                trials_per_len=10,
                distractor_frac=0.5,
                seed=20261214,
            )
            self.assertEqual(len(real_trials), 30)
            for tr in real_trials:
                self.assertLessEqual(abs(tr["actual_tokens"] - tr["target_len"]), 32)
                self.assertLessEqual(abs(tr["actual_depth"] - tr["target_depth"]), 0.05)
                self.assertEqual(tr["filler_sentences_count"], tr["unique_filler_sentences"])

    def test_niah_grader_strict_and_eval_prefill_step_size(self) -> None:
        # Strict grader checks (including Bug #3 regressions: '.48291' and '-48291' must be rejected!)
        cases = [
            ("48291", "48291", True),
            ("The secret archive passkey is 48291.", "48291", True),
            ("48291 48291", "48291", True),
            ("<think>Wait, maybe 12345? No.</think>48291", "48291", True),
            ("12345", "48291", False),
            ("4829", "48291", False),
            ("148291", "48291", False),
            ("482910", "48291", False),
            ("48291.5", "48291", False),
            ("0.48291", "48291", False),
            (".48291", "48291", False),
            ("-48291", "48291", False),
            ("48291 or 12345", "48291", False),
            ("<think>48291</think>no digits here", "48291", False),
            ("", "48291", False),
        ]
        for resp, pk, exp in cases:
            with self.subTest(resp=resp):
                _, ok = p3.grade_niah_response(resp, pk)
                self.assertEqual(ok, exp, f"grade_niah_response({resp!r}, {pk!r}) expected {exp}")

        # End-to-end eval_niah_greedy with prefill_step_size=8 on tiny Qwen4 (exercises real mlx_lm.generate.generate)
        model = _make_tiny_qwen4(num_hidden_layers=4, hidden_size=64, vocab_size=128, seed=71)
        tok = _make_tiny_tokenizer(vocab_size=128)
        trials = p3.build_niah_trials(tok, lengths=(48,), depths=(0.3, 0.7), trials_per_len=2, distractor_frac=0.5, seed=7)
        with p3.P3HookContext(model, {"qsa_rand_matched_thresh": 0.1, "seed": 7}) as ctx:
            res = p3.eval_niah_greedy(
                model,
                tok,
                trials,
                max_tokens=4,
                prefill_step_size=8,
                hook_ctx=ctx,
            )
            tel = ctx.get_mask_telemetry()["qsa"]
        self.assertEqual(res["total"], 2)
        self.assertTrue(res["complete"])
        self.assertIn("48", res["by_length"])
        self.assertIn("0.3", res["by_depth"])
        self.assertIn("0.7", res["by_depth"])
        self.assertEqual(tel["overall"]["per_token_mismatch_count"], 0)
        self.assertTrue(p3.all_metrics_finite(res))

    def test_arc_challenge_logprob_exact_scoring_and_numeric_labels(self) -> None:
        model = _make_tiny_qwen4(num_hidden_layers=2, hidden_size=64, vocab_size=128, seed=79)
        tok = _make_tiny_tokenizer(vocab_size=128)
        problems = [
            {
                "id": "arc-1",
                "question": "Which substance is water?",
                "choices": {"label": ["A", "B", "C", "D"], "text": ["H2O", "CO2", "O2", "N2"]},
                "answerKey": "A",
            },
            {
                "id": "arc-2",
                "question": "Which planet is third from the Sun?",
                "choices": {"label": ["1", "2", "3", "4"], "text": ["Mercury", "Venus", "Earth", "Mars"]},
                "answerKey": "3",  # numeric ARC label -> normalized to 'C'
            },
        ]
        res = p3.eval_arc_challenge_logprob(model, tok, n=2, problems=problems)
        self.assertEqual(res["total"], 2)
        self.assertTrue(res["complete"])
        self.assertEqual(res["records"][0]["gold"], "A")
        self.assertEqual(res["records"][1]["gold"], "C")

        # Verify exact logsumexp({tok(L), tok(' ' + L)}) scoring parity on item 0
        p0 = problems[0]
        prompt0 = p3._apply_chat_template_safe(
            tok,
            [
                {
                    "role": "system",
                    "content": "You are a science assistant. Output ONLY the single answer letter (A, B, C, or D).",
                },
                {
                    "role": "user",
                    "content": "\n".join(
                        [
                            f"Question: {p0['question']}",
                            "Choices:",
                            "A. H2O",
                            "B. CO2",
                            "C. O2",
                            "D. N2",
                            "Answer with ONLY the single letter of the correct choice.",
                        ]
                    ),
                },
            ],
            enable_thinking=False,
        )
        tok_ids = p3._encode_prompt_ids(tok, prompt0)
        logits = model(mx.array([tok_ids], dtype=mx.int32), cache=None)[0, -1, :].astype(mx.float32)
        logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        mx.eval(logp)
        for ch in ("A", "B", "C", "D"):
            cids = p3._choice_letter_token_ids(tok, ch)
            vals = [float(logp[c].item()) for c in cids]
            m_v = max(vals)
            ref_score = m_v + math.log(sum(math.exp(v - m_v) for v in vals))
            self.assertAlmostEqual(res["records"][0]["scores"][ch], round(ref_score, 4), places=4)


# ---------------------------------------------------------------------------
# 5. Claim 4: Qwen3.5 Adapter (MoE & Dense BF16) + `--resume` Idempotency
# ---------------------------------------------------------------------------
class TestQwen35AdapterAndResume(unittest.TestCase):
    def test_qwen35_moe_and_dense_bf16_census_selection_skips_and_restore(self) -> None:
        tok = _make_tiny_tokenizer(vocab_size=128)
        ids = mx.array([[3, 7, 11, 15, 19, 23]], dtype=mx.int32)

        for label, model in (
            ("MoE", _make_tiny_qwen35(num_hidden_layers=8, hidden_size=64, vocab_size=128, moe=True, seed=83)),
            ("DenseBF16", _make_tiny_qwen35(num_hidden_layers=8, hidden_size=64, vocab_size=128, moe=False, bf16=True, seed=89)),
        ):
            with self.subTest(variant=label):
                base_logits = model(ids, cache=None)
                mx.eval(base_logits)
                lm = model.model.language_model
                orig_calls = {
                    type(lm.layers[0]): type(lm.layers[0]).__call__,
                    type(lm.layers[3].self_attn): type(lm.layers[3].self_attn).__call__,
                    type(lm.layers[3].self_attn.q_proj): type(lm.layers[3].self_attn.q_proj).__call__,
                    type(lm.layers[0].linear_attn): type(lm.layers[0].linear_attn).__call__,
                    type(lm.layers[0].linear_attn.norm): type(lm.layers[0].linear_attn.norm).__call__,
                }

                # 1. Passive census is 100% bit-exact untouched and produces complete layer metrics
                with p3.Qwen35HookContext(model, {"passive_census": True}) as qctx:
                    cen_logits = model(ids, cache=None)
                    mx.eval(cen_logits)
                    qctx.reset_telemetry()
                    cen_logits2 = model(ids, cache=None)
                    mx.eval(cen_logits2)
                    census = qctx.summarize_census()
                self.assertTrue(mx.array_equal(cen_logits, base_logits))
                self.assertTrue(mx.array_equal(cen_logits2, base_logits))
                self.assertEqual(len(census["layers"]), 8)
                self.assertIn("attn_gate_mean", census["layers"]["3"])
                self.assertIn("dn_sigmoid_z_mean", census["layers"]["1"])
                self.assertIn("dn_abs_silu_z_lt_01", census["layers"]["1"])

                # 2. Auto-selection excludes L0 and keeps quiet & open strictly disjoint
                sel = p3.select_qwen35_extreme_layers(census, top_k=2, exclude_l0=True, dn_metric="abs_silu")
                self.assertEqual(sel["dn_selection_metric"], "abs_silu")
                self.assertNotIn(0, sel["quiet_dn_layers"])
                self.assertNotIn(0, sel["open_dn_layers"])
                self.assertEqual(set(sel["quiet_attn_layers"]) & set(sel["open_attn_layers"]), set())
                self.assertEqual(set(sel["quiet_dn_layers"]) & set(sel["open_dn_layers"]), set())
                self.assertEqual(len(sel["quiet_attn_layers"]), 1)  # 2 attn layers -> k_eff=1
                self.assertEqual(len(sel["open_attn_layers"]), 1)
                self.assertEqual(len(sel["quiet_dn_layers"]), 2)
                self.assertEqual(len(sel["open_dn_layers"]), 2)

                # 3. Layer skips (fa_idx=3, non-fa=7, dn=0, dn=5) advance KVCache & ArraysCache during generate!
                for skip_cfg in (
                    {"skip_attn_layers": [3]},
                    {"skip_attn_layers": [7]},
                    {"skip_dn_layers": [0]},
                    {"skip_dn_layers": [5]},
                ):
                    with p3.Qwen35HookContext(model, skip_cfg):
                        cache = model.make_cache()
                        o_p = model(ids, cache=cache)
                        mx.eval(o_p)
                        # fa_idx KVCache offset MUST equal 6 even when fa_idx=3 is skipped!
                        self.assertEqual(cache[lm.fa_idx].offset, 6)
                        o_d = model(mx.array([[9]], dtype=mx.int32), cache=cache)
                        mx.eval(o_d)
                        self.assertEqual(cache[lm.fa_idx].offset, 7)

                        gen_txt = generate(
                            model,
                            tok,
                            prompt="alpha beta gamma delta epsilon zeta eta theta",
                            max_tokens=4,
                            verbose=False,
                            sampler=None,
                            prefill_step_size=4,
                        )
                        self.assertGreater(len(gen_txt), 0)

                # 4. Reversibility after forced exception
                with self.assertRaises(RuntimeError):
                    with p3.Qwen35HookContext(
                        model,
                        {"attn_rand_matched_thresh": 0.1, "dn_abs_silu_rand_matched_thresh": 0.1, "passive_census": True},
                    ):
                        mx.eval(model(ids, cache=None))
                        raise RuntimeError("Forced Qwen3.5 failure")

                for cls, fn in orig_calls.items():
                    self.assertIs(cls.__call__, fn, f"Qwen3.5 {cls.__name__}.__call__ leaked after exception")
                after_logits = model(ids, cache=None)
                mx.eval(after_logits)
                self.assertTrue(mx.array_equal(after_logits, base_logits))

    def test_qwen35_dn_abs_silu_vs_sigmoid_preserves_silu_and_matched_controls(self) -> None:
        model = _make_tiny_qwen35(num_hidden_layers=4, hidden_size=64, vocab_size=128, moe=True, seed=97)
        norm0 = model.model.language_model.layers[0].linear_attn.norm

        # 6 crafted z values covering all quadrants of silu(z) vs sigmoid(z) at thresh=0.1:
        #   z = -5.0: sigmoid=0.0067 (<0.1), silu=-0.0335 (|silu|<0.1)  -> BOTH drop
        #   z = -3.0: sigmoid=0.0474 (<0.1), silu=-0.1423 (|silu|>=0.1) -> sigmoid drops, abs_silu KEEPS silu(-3.0)!
        #   z = -1.0: sigmoid=0.2689 (>=0.1), silu=-0.2689 (|silu|>=0.1)-> BOTH KEEP silu(-1.0) (never zero all z<0!)
        #   z = -0.1: sigmoid=0.4750 (>=0.1), silu=-0.0475 (|silu|<0.1) -> abs_silu drops, sigmoid KEEPS silu(-0.1)!
        #   z = +0.1: sigmoid=0.5250 (>=0.1), silu=+0.0525 (|silu|<0.1) -> abs_silu drops, sigmoid KEEPS silu(+0.1)!
        #   z = +2.0: sigmoid=0.8808 (>=0.1), silu=+1.7616 (|silu|>=0.1)-> BOTH KEEP silu(+2.0)!
        z_vals = np.array([-5.0, -3.0, -1.0, -0.1, 0.1, 2.0] + [2.0] * 10, dtype=np.float32)
        z_mx = mx.broadcast_to(mx.array(z_vals)[None, None, None, :], (1, 1, 4, 16))
        h_mx = mx.ones((1, 1, 4, 16), dtype=mx.float32)
        mx.eval(z_mx, h_mx)

        x_norm = mx.fast.rms_norm(h_mx, norm0.weight, norm0.eps).astype(mx.float32)
        silu_ref = nn.silu(z_mx)
        mx.eval(x_norm, silu_ref)

        # A. PRIMARY: dn_abs_silu_z_threshold=0.1
        with p3.Qwen35HookContext(model, {"dn_abs_silu_z_threshold": 0.1, "dn_layers": [0]}) as ctx_as:
            out_as = norm0(h_mx, z_mx)
            mx.eval(out_as)
            tel_as = ctx_as.get_mask_telemetry()["deltanet"]
        exp_as_keep = mx.abs(silu_ref) >= 0.1
        exp_as = x_norm * mx.where(exp_as_keep, silu_ref, 0.0)
        mx.eval(exp_as)
        self.assertTrue(mx.allclose(out_as, exp_as, atol=1e-5))
        # Verify z=-3.0 (index 1) and z=-1.0 (index 2) kept negative silu(z), NOT zeroed!
        o_as_np = np.array(out_as[0, 0, 0])
        self.assertEqual(o_as_np[0], 0.0)  # z=-5.0 dropped
        self.assertLess(o_as_np[1], -0.1)  # z=-3.0 survived with negative silu
        self.assertLess(o_as_np[2], -0.2)  # z=-1.0 survived with negative silu
        self.assertEqual(o_as_np[3], 0.0)  # z=-0.1 dropped
        self.assertEqual(o_as_np[4], 0.0)  # z=+0.1 dropped
        self.assertGreater(o_as_np[5], 1.5)  # z=+2.0 survived
        self.assertEqual(tel_as["overall"]["real_lt_thresh_count"], 3 * 4)
        self.assertEqual(tel_as["overall"]["sigmoid_z_lt_thresh_count"], 2 * 4)

        # B. SECONDARY: dn_sigmoid_z_threshold=0.1 (must preserve silu(z) on surviving channels!)
        with p3.Qwen35HookContext(model, {"dn_sigmoid_z_threshold": 0.1, "dn_layers": [0]}) as ctx_sg:
            out_sg = norm0(h_mx, z_mx)
            mx.eval(out_sg)
            tel_sg = ctx_sg.get_mask_telemetry()["deltanet"]
        exp_sg_keep = mx.sigmoid(z_mx) >= 0.1
        exp_sg = x_norm * mx.where(exp_sg_keep, silu_ref, 0.0)
        mx.eval(exp_sg)
        self.assertTrue(mx.allclose(out_sg, exp_sg, atol=1e-5))
        o_sg_np = np.array(out_sg[0, 0, 0])
        self.assertEqual(o_sg_np[0], 0.0)  # z=-5.0 dropped
        self.assertEqual(o_sg_np[1], 0.0)  # z=-3.0 dropped
        self.assertLess(o_sg_np[2], -0.2)  # z=-1.0 survived with negative silu!
        self.assertLess(o_sg_np[3], -0.04)  # z=-0.1 survived with negative silu!
        self.assertGreater(o_sg_np[5], 1.5)  # z=+2.0 survived with silu (+1.76), NOT sigmoid (+0.88)!
        self.assertEqual(tel_sg["overall"]["real_lt_thresh_count"], 2 * 4)
        self.assertEqual(tel_sg["overall"]["abs_silu_z_lt_thresh_count"], 3 * 4)

        # C. Exact matched-sparsity random & pre-gate magnitude controls + thresh=0.0 bit-exact parity
        ids = mx.array([[3, 7, 11, 15, 19]], dtype=mx.int32)
        base_out = model(ids, cache=None)
        mx.eval(base_out)
        with p3.Qwen35HookContext(model, {"attn_gate_threshold": 0.0, "dn_abs_silu_z_threshold": 0.0}):
            out_t0 = model(ids, cache=None)
            mx.eval(out_t0)
        self.assertTrue(mx.allclose(out_t0, base_out, atol=1e-5))

        for cfg, key in (
            ({"dn_abs_silu_rand_matched_thresh": 0.1, "seed": 2026}, "deltanet"),
            ({"dn_abs_silu_pregate_mag_matched_thresh": 0.1}, "deltanet"),
            ({"dn_rand_matched_thresh": 0.1, "seed": 2026}, "deltanet"),
            ({"attn_rand_matched_thresh": 0.1, "seed": 2026}, "attn"),
            ({"attn_pregate_mag_matched_thresh": 0.1}, "attn"),
        ):
            with p3.Qwen35HookContext(model, cfg) as qctx:
                mx.eval(model(ids, cache=None))
                tel = qctx.get_mask_telemetry()[key]
            self.assertEqual(tel["overall"]["per_token_mismatch_count"], 0)
            self.assertEqual(tel["overall"]["dropped_count"], tel["overall"]["real_lt_thresh_count"])

    def test_resume_checkpoint_idempotency_and_gsm8k_extension(self) -> None:
        model = _make_tiny_qwen35(
            num_hidden_layers=8, hidden_size=64, vocab_size=128, moe=False, bf16=True, seed=103
        )
        tok = _make_tiny_tokenizer(vocab_size=128)
        chunks = {
            "english": [[3, 5, 7, 9, 11, 13]],
            "math": [[4, 6, 8, 10, 12, 14]],
            "python": [[5, 8, 11, 14, 17, 20]],
        }
        gsm_probs = [
            {"question": "What is 1 + 1?", "answer": "#### 2"},
            {"question": "What is 2 + 2?", "answer": "#### 4"},
            {"question": "What is 3 + 3?", "answer": "#### 6"},
        ]
        arc_probs = [
            {
                "id": "a1",
                "question": "Water formula?",
                "choices": {"label": ["A", "B", "C", "D"], "text": ["H2O", "CO2", "O2", "N2"]},
                "answerKey": "A",
            },
            {
                "id": "a2",
                "question": "Salt formula?",
                "choices": {"label": ["A", "B", "C", "D"], "text": ["NaCl", "HCl", "KCl", "LiCl"]},
                "answerKey": "A",
            },
        ]

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "p3_resume_test.json"
            payload: dict[str, object] = {"meta": {"seed": 2026}, "sections": {}}

            def _save() -> None:
                payload["meta"]["all_metrics_finite"] = p3.all_metrics_finite(payload)  # type: ignore[index]
                save_json_atomic(ckpt, payload)

            # Run 1: full section with gsm8k_n=2, arc_n=2
            sec1 = p3.run_qwen35_p3_section(
                "synthetic/qwen35-dense-bf16",
                payload,
                _save,
                section_key="qwen35_bf16",
                gsm8k_n=2,
                gsm8k_max_tokens=3,
                arc_n=2,
                seed=2026,
                model_and_tokenizer=(model, tok),
                chunks_by_domain=chunks,
                gsm8k_problems=gsm_probs,
                arc_problems=arc_probs,
                check_baseline_floor=False,
            )
            self.assertTrue(ckpt.is_file())
            loaded = json.loads(ckpt.read_text(encoding="utf-8"))
            self.assertTrue(p3.all_metrics_finite(loaded))
            self.assertTrue(loaded["meta"]["all_metrics_finite"])
            s_loaded = loaded["sections"]["qwen35_bf16"]
            self.assertIn("passive_census", s_loaded)
            self.assertIn("selected_extreme_layers", s_loaded)
            self.assertIn("spearman_attn", s_loaded["attn_all_layers_ppl_sweep"])
            for arm_k in (
                "baseline",
                "dn_abs_silu_z_lt_01",
                "dn_abs_silu_rand_matched",
                "dn_abs_silu_pregate_mag_matched",
                "dn_sigmoid_z_lt_01",
                "dn_rand_matched",
                "attn_gate_lt_01",
                "attn_rand_matched",
                "attn_pregate_mag_matched",
            ):
                self.assertIn(arm_k, s_loaded["arms"])
                self.assertEqual(s_loaded["arms"][arm_k]["status"], "complete")
                self.assertEqual(s_loaded["arms"][arm_k]["gsm8k"]["total"], 2)
                self.assertEqual(s_loaded["arms"][arm_k]["arc"]["total"], 2)

            # Run 2 (--resume with identical n=2): MUST execute ZERO PPL / GSM8K / ARC model evals!
            def _save2() -> None:
                loaded["meta"]["all_metrics_finite"] = p3.all_metrics_finite(loaded)
                save_json_atomic(ckpt, loaded)

            with (
                mock.patch.object(p3, "eval_domains_ppl_with_pos2", side_effect=AssertionError("Should skip PPL on resume!")),
                mock.patch.object(p3, "eval_gsm8k_p3", side_effect=AssertionError("Should skip GSM8K on resume!")),
                mock.patch.object(p3, "eval_arc_challenge_logprob", side_effect=AssertionError("Should skip ARC on resume!")),
            ):
                sec2 = p3.run_qwen35_p3_section(
                    "synthetic/qwen35-dense-bf16",
                    loaded,
                    _save2,
                    section_key="qwen35_bf16",
                    gsm8k_n=2,
                    gsm8k_max_tokens=3,
                    arc_n=2,
                    seed=2026,
                    model_and_tokenizer=(model, tok),
                    chunks_by_domain=chunks,
                    gsm8k_problems=gsm_probs,
                    arc_problems=arc_probs,
                    check_baseline_floor=False,
                )
            self.assertEqual(sec2["arms"]["baseline"]["ppl"], sec1["arms"]["baseline"]["ppl"])
            self.assertEqual(sec2["head_to_head"], sec1["head_to_head"])

            # Run 3: eval_gsm8k_p3 existing_records extension (2 -> 3) preserves records [0, 1] and runs ONLY idx=2!
            orig_recs = list(sec2["arms"]["baseline"]["gsm8k"]["records"])
            ext_res = p3.eval_gsm8k_p3(
                model,
                tok,
                n=3,
                max_tokens=3,
                problems=gsm_probs,
                existing_records=orig_recs,
                check_baseline_floor=False,
            )
            self.assertEqual(ext_res["total"], 3)
            self.assertEqual(ext_res["records"][:2], orig_recs)
            self.assertEqual(ext_res["records"][2]["idx"], 2)

    def test_paired_eval_stats_exact_idx_mixed_n_and_guards(self) -> None:
        # 1. Mixed-N (500 vs 200 and 200 vs 500) exact idx shared-prefix pairing
        base_500 = [{"idx": i, "ok": (i % 5 != 0)} for i in range(500)]
        arm_500 = [{"idx": i, "ok": (i % 7 != 0)} for i in range(500)]
        arm_200 = list(arm_500[:200])
        base_200 = list(base_500[:200])

        ref_200 = p3.paired_eval_stats(base_200, arm_200, n_resamples=200, seed=42)
        mix_500_200 = p3.paired_eval_stats(base_500, arm_200, n_resamples=200, seed=42)
        mix_200_500 = p3.paired_eval_stats(base_200, arm_500, n_resamples=200, seed=42)
        full_500 = p3.paired_eval_stats(base_500, arm_500, n_resamples=200, seed=42)

        self.assertEqual(mix_500_200["mcnemar"]["n"], 200)
        self.assertEqual(mix_200_500["mcnemar"]["n"], 200)
        self.assertEqual(full_500["mcnemar"]["n"], 500)
        self.assertEqual(mix_500_200, ref_200)
        self.assertEqual(mix_200_500, ref_200)

        # 2. Out-of-order arm records MUST align by exact idx, not raw position
        arm_200_rev = list(reversed(arm_200))
        mix_rev = p3.paired_eval_stats(base_500, arm_200_rev, n_resamples=200, seed=42)
        self.assertEqual(mix_rev, ref_200)

        # 3. NIAH trial_idx pairing (including non-contiguous subset IDs)
        niah_base = [{"trial_idx": t, "ok": (t % 3 != 0)} for t in (0, 2, 4, 6, 8)]
        niah_arm = [{"trial_idx": t, "ok": (t % 4 != 0)} for t in (4, 0, 2)]
        niah_stats = p3.paired_eval_stats(niah_base, niah_arm, n_resamples=100, seed=7)
        self.assertEqual(niah_stats["mcnemar"]["n"], 3)
        # idx=0: F vs F (n00), idx=2: T vs T (n11), idx=4: T vs F (n10)
        self.assertEqual(niah_stats["mcnemar"]["n00"], 1)
        self.assertEqual(niah_stats["mcnemar"]["n11"], 1)
        self.assertEqual(niah_stats["mcnemar"]["n10"], 1)
        self.assertEqual(niah_stats["mcnemar"]["n01"], 0)

        # 4. Guards against misaligned IDs, duplicate IDs, missing keys, and key mismatch
        with self.assertRaises(ValueError):
            p3.paired_eval_stats(
                [{"idx": 0, "ok": True}, {"idx": 1, "ok": True}, {"idx": 2, "ok": False}],
                [{"idx": 1, "ok": True}, {"idx": 2, "ok": False}, {"idx": 3, "ok": True}],
                n_resamples=50,
            )
        with self.assertRaises(ValueError):
            p3.paired_eval_stats(
                [{"idx": 0, "ok": True}, {"idx": 0, "ok": False}],
                [{"idx": 0, "ok": True}, {"idx": 1, "ok": False}],
                n_resamples=50,
            )
        with self.assertRaises(ValueError):
            p3.paired_eval_stats(
                [{"idx": 0, "ok": True}, {"ok": False}],
                [{"idx": 0, "ok": True}, {"idx": 1, "ok": False}],
                n_resamples=50,
            )
        with self.assertRaises(ValueError):
            p3.paired_eval_stats(
                [{"idx": 0, "ok": True}],
                [{"trial_idx": 0, "ok": True}],
                n_resamples=50,
            )

        # 5. Legacy records without idx/trial_idx fall back cleanly to positional prefix
        legacy = p3.paired_eval_stats(
            [{"ok": True}, {"ok": False}, {"ok": True}],
            [{"ok": True}, {"ok": True}],
            n_resamples=50,
            seed=7,
        )
        self.assertEqual(legacy["mcnemar"]["n"], 2)
        self.assertEqual(legacy["mcnemar"]["n11"], 1)
        self.assertEqual(legacy["mcnemar"]["n01"], 1)

    def test_only_arms_filtering_baseline_extension_and_mixed_n_sections(self) -> None:
        # 1. CLI parsing and validation (valid allowlists pass; typo fails loudly before GPU load)
        parsed = p3.parse_args(
            [
                "--sections",
                "qwen4_c2,qwen4_c3a",
                "--only-arms",
                "qwen4_baseline,dn_z_lt_01,dn_pregate_mag_matched,ple_4kb_mean",
                "--gsm8k-n",
                "500",
                "--resume",
            ]
        )
        only_set = p3._normalize_only_arms(parsed.only_arms)
        self.assertEqual(
            only_set,
            {"qwen4_baseline", "dn_z_lt_01", "dn_pregate_mag_matched", "ple_4kb_mean"},
        )
        p3._validate_only_arms_for_sections(only_set, ["qwen4_c2", "qwen4_c3a"])
        with self.assertRaises(ValueError):
            p3._validate_only_arms_for_sections({"dn_z_lt01_typo"}, ["qwen4_c2"])

        # 2. End-to-end CPU section filtering + baseline 2->4 extension + mixed-N (4 vs 2) coexistence
        model = _make_tiny_qwen4(num_hidden_layers=8, hidden_size=64, vocab_size=128, seed=131)
        tok = _make_tiny_tokenizer(vocab_size=128)
        chunks = {
            "english": [[3, 5, 7, 9, 11, 13]],
            "math": [[4, 6, 8, 10, 12, 14]],
            "python": [[5, 8, 11, 14, 17, 20]],
        }
        gsm_probs = [
            {"question": f"What is {i} + {i}?", "answer": f"#### {2 * i}"}
            for i in range(1, 5)
        ]
        arc_probs = [
            {
                "id": f"arc_{i}",
                "question": f"Pick choice A for q{i}?",
                "choices": {"label": ["A", "B", "C", "D"], "text": ["yes", "no", "maybe", "none"]},
                "answerKey": "A",
            }
            for i in range(2)
        ]

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "p3_only_arms_test.json"
            payload: dict[str, object] = {"meta": {"seed": 2026}, "sections": {}}

            def _save() -> None:
                payload["meta"]["all_metrics_finite"] = p3.all_metrics_finite(payload)  # type: ignore[index]
                save_json_atomic(ckpt, payload)

            # Seed initial N=2 arms selectively via --only-arms (proving sweeps & unselected arms are skipped)
            p3.run_qwen4_c1_section(
                model,
                tok,
                chunks,
                payload,
                _save,
                gsm8k_n=2,
                gsm8k_max_tokens=2,
                seed=2026,
                check_baseline_floor=False,
                only_arms={"qsa_L31_drop_top5pct"},
                gsm8k_problems=gsm_probs,
            )
            self.assertEqual(payload["qwen4_baseline"]["gsm8k"]["total"], 2)  # type: ignore[index]
            c1_sec = payload["sections"]["qwen4_c1"]  # type: ignore[index]
            self.assertNotIn("full_stack_ppl_sweep", c1_sec)
            self.assertEqual(set(c1_sec["arms"].keys()), {"baseline", "qsa_L31_drop_top5pct"})

            p3.run_qwen4_c2_section(
                model,
                tok,
                chunks,
                payload,
                _save,
                gsm8k_n=2,
                gsm8k_max_tokens=2,
                seed=2026,
                check_baseline_floor=False,
                only_arms={"dn_z_lt_01", "dn_rand_matched", "dn_pregate_mag_matched"},
                gsm8k_problems=gsm_probs,
            )
            c2_sec = payload["sections"]["qwen4_c2"]  # type: ignore[index]
            self.assertNotIn("threshold_ppl_sweep", c2_sec)
            self.assertEqual(
                set(c2_sec["arms"].keys()),
                {"dn_z_lt_01", "dn_rand_matched", "dn_pregate_mag_matched"},
            )
            self.assertEqual(c2_sec["arms"]["dn_rand_matched"]["gsm8k"]["total"], 2)

            p3.run_qwen4_c3a_section(
                model,
                tok,
                chunks,
                payload,
                _save,
                gsm8k_n=2,
                gsm8k_max_tokens=2,
                seed=2026,
                check_baseline_floor=False,
                only_arms={"no_ple", "ple_4kb_mean"},
                gsm8k_problems=gsm_probs,
            )
            c3a_sec = payload["sections"]["qwen4_c3a"]  # type: ignore[index]
            self.assertEqual(set(c3a_sec["arms"].keys()), {"no_ple", "ple_4kb_mean"})

            p3.run_qwen4_c3b_section(
                model,
                tok,
                chunks,
                payload,
                _save,
                run_gsm8k=False,
                seed=2026,
                check_baseline_floor=False,
                only_arms={"ple_pos01_zero"},
                gsm8k_problems=gsm_probs,
            )
            c3b_sec = payload["sections"]["qwen4_c3b"]  # type: ignore[index]
            self.assertEqual(set(c3b_sec["arms"].keys()), {"ple_pos01_zero"})

            p3.run_qwen4_arc_section(
                model,
                tok,
                chunks,
                payload,
                _save,
                arc_n=2,
                seed=2026,
                problems=arc_probs,
                only_arms={"baseline", "qsa_L31_drop_top5pct"},
            )
            arc_sec = payload["sections"]["qwen4_arc"]  # type: ignore[index]
            self.assertEqual(set(arc_sec["arms"].keys()), {"baseline", "qsa_L31_drop_top5pct"})

            p3.run_qwen4_niah_section(
                model,
                tok,
                payload,
                _save,
                lengths=(48,),
                depths=(0.3, 0.7),
                trials_per_len=2,
                max_tokens=2,
                prefill_step_size=16,
                seed=2026,
                only_arms={"baseline", "skip_qsa_L31"},
            )
            niah_sec = payload["sections"]["qwen4_niah"]  # type: ignore[index]
            self.assertEqual(set(niah_sec["arms"].keys()), {"baseline", "skip_qsa_L31"})

            # Now expand ONLY dn_z_lt_01 + dn_pregate_mag_matched (c2) and ple_4kb_mean (c3a) to N=4!
            # Top-level qwen4_baseline MUST auto-extend 2 -> 4, preserving idx [0, 1],
            # while dn_rand_matched and no_ple MUST stay untouched at N=2!
            orig_base_2 = list(payload["qwen4_baseline"]["gsm8k"]["records"])  # type: ignore[index]
            orig_rand_rec = list(c2_sec["arms"]["dn_rand_matched"]["gsm8k"]["records"])
            orig_nople_rec = list(c3a_sec["arms"]["no_ple"]["gsm8k"]["records"])

            p3.run_qwen4_c2_section(
                model,
                tok,
                chunks,
                payload,
                _save,
                gsm8k_n=4,
                gsm8k_max_tokens=2,
                seed=2026,
                check_baseline_floor=False,
                only_arms={"dn_z_lt_01", "dn_pregate_mag_matched"},
                gsm8k_problems=gsm_probs,
            )
            self.assertEqual(payload["qwen4_baseline"]["gsm8k"]["total"], 4)  # type: ignore[index]
            self.assertEqual(payload["qwen4_baseline"]["gsm8k"]["records"][:2], orig_base_2)  # type: ignore[index]
            self.assertEqual(c2_sec["arms"]["dn_z_lt_01"]["gsm8k"]["total"], 4)
            self.assertEqual(c2_sec["arms"]["dn_pregate_mag_matched"]["gsm8k"]["total"], 4)
            self.assertEqual(c2_sec["arms"]["dn_rand_matched"]["gsm8k"]["total"], 2)
            self.assertEqual(c2_sec["arms"]["dn_rand_matched"]["gsm8k"]["records"], orig_rand_rec)
            self.assertEqual(c2_sec["arms"]["dn_z_lt_01"]["vs_baseline"]["mcnemar"]["n"], 4)
            self.assertEqual(
                c2_sec["head_to_head"]["dn_z_lt_01_vs_dn_pregate_mag_matched"]["mcnemar"]["n"], 4
            )
            self.assertEqual(
                c2_sec["head_to_head"]["dn_z_lt_01_vs_dn_rand_matched"]["mcnemar"]["n"], 2
            )

            p3.run_qwen4_c3a_section(
                model,
                tok,
                chunks,
                payload,
                _save,
                gsm8k_n=4,
                gsm8k_max_tokens=2,
                seed=2026,
                check_baseline_floor=False,
                only_arms={"ple_4kb_mean"},
                gsm8k_problems=gsm_probs,
            )
            self.assertEqual(c3a_sec["arms"]["ple_4kb_mean"]["gsm8k"]["total"], 4)
            self.assertEqual(c3a_sec["arms"]["no_ple"]["gsm8k"]["total"], 2)
            self.assertEqual(c3a_sec["arms"]["no_ple"]["gsm8k"]["records"], orig_nople_rec)
            self.assertEqual(c3a_sec["arms"]["ple_4kb_mean"]["vs_baseline"]["mcnemar"]["n"], 4)
            self.assertEqual(c3a_sec["head_to_head"]["ple_4kb_mean_vs_no_ple"]["mcnemar"]["n"], 2)

            # Running qsa_L31_drop_rand5pct at N=2 when qwen4_baseline is ALREADY N=4:
            # MUST NOT shrink qwen4_baseline, MUST pair vs_baseline on shared N=2, and compute h2h!
            p3.run_qwen4_c1_section(
                model,
                tok,
                chunks,
                payload,
                _save,
                gsm8k_n=2,
                gsm8k_max_tokens=2,
                seed=2026,
                check_baseline_floor=False,
                only_arms={"qsa_L31_drop_rand5pct"},
                gsm8k_problems=gsm_probs,
            )
            self.assertEqual(payload["qwen4_baseline"]["gsm8k"]["total"], 4)  # type: ignore[index]
            self.assertEqual(c1_sec["arms"]["baseline"]["gsm8k"]["total"], 2)
            self.assertEqual(c1_sec["arms"]["qsa_L31_drop_rand5pct"]["gsm8k"]["total"], 2)
            self.assertEqual(c1_sec["arms"]["qsa_L31_drop_rand5pct"]["vs_baseline"]["mcnemar"]["n"], 2)
            self.assertEqual(
                c1_sec["head_to_head"]["qsa_L31_drop_top5pct_vs_qsa_L31_drop_rand5pct"]["mcnemar"]["n"],
                2,
            )

            # And ARC qsa_L31_drop_rand5pct skips PLE mean computation and populates h2h cleanly
            with (
                mock.patch.object(p3, "compute_empirical_ple_mean", side_effect=AssertionError("Should skip emp PLE mean!")),
                mock.patch.object(p3, "compute_data_free_ple_table_mean", side_effect=AssertionError("Should skip df PLE mean!")),
            ):
                p3.run_qwen4_arc_section(
                    model,
                    tok,
                    chunks,
                    payload,
                    _save,
                    arc_n=2,
                    seed=2026,
                    problems=arc_probs,
                    only_arms={"qsa_L31_drop_rand5pct"},
                )
            self.assertEqual(arc_sec["arms"]["qsa_L31_drop_rand5pct"]["arc"]["total"], 2)
            self.assertEqual(
                arc_sec["head_to_head"]["qsa_L31_drop_top5pct_vs_qsa_L31_drop_rand5pct"]["mcnemar"]["n"],
                2,
            )

            # And --only-arms baseline alone extends top-level qwen4_baseline without running any arm
            with mock.patch.object(
                p3,
                "eval_gsm8k_p3",
                wraps=p3.eval_gsm8k_p3,
            ) as spy_gsm:
                p3.run_qwen4_c2_section(
                    model,
                    tok,
                    chunks,
                    payload,
                    _save,
                    gsm8k_n=4,
                    gsm8k_max_tokens=2,
                    seed=2026,
                    check_baseline_floor=False,
                    only_arms={"baseline"},
                    gsm8k_problems=gsm_probs,
                )
                self.assertEqual(spy_gsm.call_count, 0)  # already N=4, 0 arms run

            self.assertTrue(p3.all_metrics_finite(payload))

    def test_merge_mask_telemetry_base_aux_rand_and_immutability(self) -> None:
        # 1. Empty / None inputs
        self.assertEqual(p3._merge_mask_telemetry(None, None), {})
        self.assertEqual(p3._merge_mask_telemetry({}, {}), {})

        prev_tel = {
            "deltanet": {
                "overall": {
                    "mode": "q35_dn_abs_silu_rand_matched",
                    "total_channels": 100,
                    "real_lt_thresh_count": 20,
                    "dropped_count": 20,
                    "dropped_rand_count": 20,
                    "real_lt_thresh_frac": 0.2,
                    "dropped_frac": 0.2,
                    "dropped_rand_frac": 0.2,
                    "per_token_mismatch_count": 0,
                    "sigmoid_z_lt_thresh_count": 10,
                    "sigmoid_z_lt_thresh_frac": 0.1,
                },
                "per_layer": {
                    "1": {
                        "total_channels": 100,
                        "real_lt_thresh_count": 20,
                        "dropped_count": 20,
                        "dropped_rand_count": 20,
                        "real_lt_thresh_frac": 0.2,
                        "dropped_frac": 0.2,
                        "dropped_rand_frac": 0.2,
                        "per_token_mismatch_count": 0,
                        "sigmoid_z_lt_thresh_count": 10,
                        "sigmoid_z_lt_thresh_frac": 0.1,
                    }
                },
            }
        }
        new_tel = {
            "deltanet": {
                "overall": {
                    "mode": "q35_dn_abs_silu_rand_matched",
                    "total_channels": 300,
                    "real_lt_thresh_count": 100,
                    "dropped_count": 100,
                    "dropped_rand_count": 100,
                    "real_lt_thresh_frac": 0.333333,
                    "dropped_frac": 0.333333,
                    "dropped_rand_frac": 0.333333,
                    "per_token_mismatch_count": 1,
                    "sigmoid_z_lt_thresh_count": 50,
                    "sigmoid_z_lt_thresh_frac": 0.166667,
                },
                "per_layer": {
                    "1": {
                        "total_channels": 100,
                        "real_lt_thresh_count": 40,
                        "dropped_count": 40,
                        "dropped_rand_count": 40,
                        "real_lt_thresh_frac": 0.4,
                        "dropped_frac": 0.4,
                        "dropped_rand_frac": 0.4,
                        "per_token_mismatch_count": 1,
                        "sigmoid_z_lt_thresh_count": 30,
                        "sigmoid_z_lt_thresh_frac": 0.3,
                    },
                    "10": {
                        "total_channels": 200,
                        "real_lt_thresh_count": 60,
                        "dropped_count": 60,
                        "dropped_rand_count": 60,
                        "real_lt_thresh_frac": 0.3,
                        "dropped_frac": 0.3,
                        "dropped_rand_frac": 0.3,
                        "per_token_mismatch_count": 0,
                        "sigmoid_z_lt_thresh_count": 20,
                        "sigmoid_z_lt_thresh_frac": 0.1,
                    },
                },
            }
        }
        prev_copy = json.loads(json.dumps(prev_tel))
        new_copy = json.loads(json.dumps(new_tel))
        merged = p3._merge_mask_telemetry(prev_tel, new_tel)

        # Exact weighted sums & recomputed fracs (120/400 = 0.3, 60/400 = 0.15)
        ov = merged["deltanet"]["overall"]
        self.assertEqual(ov["total_channels"], 400)
        self.assertEqual(ov["real_lt_thresh_count"], 120)
        self.assertEqual(ov["dropped_count"], 120)
        self.assertEqual(ov["dropped_rand_count"], 120)
        self.assertEqual(ov["real_lt_thresh_frac"], 0.3)
        self.assertEqual(ov["dropped_frac"], 0.3)
        self.assertEqual(ov["dropped_rand_frac"], 0.3)
        self.assertEqual(ov["per_token_mismatch_count"], 1)
        self.assertEqual(ov["sigmoid_z_lt_thresh_count"], 60)
        self.assertEqual(ov["sigmoid_z_lt_thresh_frac"], 0.15)

        pl = merged["deltanet"]["per_layer"]
        self.assertEqual(list(pl.keys()), ["1", "10"])
        self.assertEqual(pl["1"]["total_channels"], 200)
        self.assertEqual(pl["1"]["dropped_count"], 60)
        self.assertEqual(pl["1"]["dropped_frac"], 0.3)
        self.assertEqual(pl["1"]["dropped_rand_count"], 60)
        self.assertEqual(pl["1"]["sigmoid_z_lt_thresh_count"], 40)
        self.assertEqual(pl["1"]["sigmoid_z_lt_thresh_frac"], 0.2)
        self.assertEqual(pl["10"]["total_channels"], 200)
        self.assertEqual(pl["10"]["sigmoid_z_lt_thresh_frac"], 0.1)

        # Asymmetric zero-channel new_tel without aux key preserves prev aux key cleanly
        empty_run = {
            "deltanet": {
                "overall": {
                    "mode": "q35_dn_abs_silu_rand_matched",
                    "total_channels": 0,
                    "real_lt_thresh_count": 0,
                    "dropped_count": 0,
                    "dropped_rand_count": 0,
                    "real_lt_thresh_frac": 0.0,
                    "dropped_frac": 0.0,
                    "dropped_rand_frac": 0.0,
                    "per_token_mismatch_count": 0,
                },
                "per_layer": {},
            }
        }
        m_asym = p3._merge_mask_telemetry(prev_tel, empty_run)
        self.assertEqual(m_asym["deltanet"]["overall"]["sigmoid_z_lt_thresh_count"], 10)
        self.assertEqual(m_asym["deltanet"]["overall"]["sigmoid_z_lt_thresh_frac"], 0.1)

        # Inputs must remain completely unmutated even after mutating output
        merged["deltanet"]["overall"]["total_channels"] = -1
        self.assertEqual(prev_tel, prev_copy)
        self.assertEqual(new_tel, new_copy)

        # Mode mismatch raises ValueError
        bad_mode = json.loads(json.dumps(new_tel))
        bad_mode["deltanet"]["overall"]["mode"] = "q35_dn_sigmoid_threshold"
        with self.assertRaises(ValueError):
            p3._merge_mask_telemetry(prev_tel, bad_mode)

        # Mixed int / str per_layer keys must sum instead of overwriting
        int_layer_tel = {
            "deltanet": {
                "overall": {
                    "mode": "dn_threshold",
                    "total_channels": 100,
                    "real_lt_thresh_count": 10,
                    "dropped_count": 10,
                    "dropped_rand_count": 0,
                    "per_token_mismatch_count": 0,
                },
                "per_layer": {
                    1: {
                        "total_channels": 100,
                        "real_lt_thresh_count": 10,
                        "dropped_count": 10,
                        "per_token_mismatch_count": 0,
                    }
                },
            }
        }
        str_layer_tel = {
            "deltanet": {
                "overall": {
                    "mode": "dn_threshold",
                    "total_channels": 200,
                    "real_lt_thresh_count": 20,
                    "dropped_count": 20,
                    "dropped_rand_count": 0,
                    "per_token_mismatch_count": 0,
                },
                "per_layer": {
                    "1": {
                        "total_channels": 200,
                        "real_lt_thresh_count": 20,
                        "dropped_count": 20,
                        "per_token_mismatch_count": 0,
                    }
                },
            }
        }
        m_mixed_keys = p3._merge_mask_telemetry(int_layer_tel, str_layer_tel)
        self.assertEqual(m_mixed_keys["deltanet"]["per_layer"]["1"]["total_channels"], 300)
        self.assertEqual(m_mixed_keys["deltanet"]["per_layer"]["1"]["dropped_count"], 30)

    def test_validate_only_arms_for_sections_qwen4_and_qwen35(self) -> None:
        # 1. Valid Qwen4 + Qwen3.5 combined allowlists (including dynamic Qwen3.5 skip names)
        p3._validate_only_arms_for_sections(
            {"dn_z_lt_01", "dn_abs_silu_z_lt_01", "skip_attn_quiet_1_L15", "skip_dn_open_2_L28"},
            ["qwen4_c2", "qwen35"],
        )
        p3._validate_only_arms_for_sections(
            {"qwen4_baseline", "qsa_L31_drop_rand5pct", "attn_pregate_mag_matched"},
            ["qwen4_c1", "qwen4_arc", "qwen35"],
        )
        p3._validate_only_arms_for_sections(
            {"skip_attn_quiet_1_L3", "dn_sigmoid_z_lt_01"},
            ["qwen35"],
        )

        # 2. Qwen4 typo MUST still fail loudly even when "qwen35" is ALSO in sections!
        with self.assertRaises(ValueError):
            p3._validate_only_arms_for_sections({"dn_z_lt01_typo"}, ["qwen4_c2", "qwen35"])
        with self.assertRaises(ValueError):
            p3._validate_only_arms_for_sections({"skip_qsa_L31"}, ["qwen4_c2", "qwen35"])
        with self.assertRaises(ValueError):
            p3._validate_only_arms_for_sections({"bogus_q35_arm"}, ["qwen35"])
        with self.assertRaises(ValueError):
            p3._validate_only_arms_for_sections({"skip_attn_quiet_0_L3"}, ["qwen35"])
        # Dynamic Qwen3.5 skip arm MUST be rejected when qwen35 is NOT requested
        with self.assertRaises(ValueError):
            p3._validate_only_arms_for_sections({"skip_attn_quiet_1_L3"}, ["qwen4_c1"])
        # Qwen4-specific qwen4_baseline alias MUST be rejected when ONLY qwen35 is requested
        with self.assertRaises(ValueError):
            p3._validate_only_arms_for_sections({"qwen4_baseline"}, ["qwen35"])
        # Plain "baseline" remains valid for qwen35 alone
        p3._validate_only_arms_for_sections({"baseline"}, ["qwen35"])

    def test_checkpoint_crash_resume_telemetry_ppl_skip_and_qwen35_upgrades(self) -> None:
        q4_model = _make_tiny_qwen4(num_hidden_layers=8, hidden_size=64, vocab_size=128, seed=149)
        for layer in q4_model.model.layers:
            if layer.layer_type == "full_attention":
                layer.self_attn.q_proj.weight = layer.self_attn.q_proj.weight * 4.0
            else:
                layer.linear_attn.in_proj_z.weight = layer.linear_attn.in_proj_z.weight * 4.0
        mx.eval(q4_model.parameters())

        q35_model = _make_tiny_qwen35(
            num_hidden_layers=8, hidden_size=64, vocab_size=128, moe=False, bf16=True, seed=151
        )
        for layer in q35_model.model.language_model.layers:
            if getattr(layer, "is_linear", False):
                layer.linear_attn.in_proj_z.weight = layer.linear_attn.in_proj_z.weight * 4.0
            else:
                layer.self_attn.q_proj.weight = layer.self_attn.q_proj.weight * 4.0
        mx.eval(q35_model.parameters())

        tok = _make_tiny_tokenizer(vocab_size=128)
        chunks = {
            "english": [[3, 5, 7, 9, 11, 13]],
            "math": [[4, 6, 8, 10, 12, 14]],
            "python": [[5, 8, 11, 14, 17, 20]],
        }
        gsm_probs = [
            {"question": f"What is {i} + {i}?", "answer": f"#### {2 * i}"}
            for i in range(1, 5)
        ]
        arc_probs = [
            {
                "id": f"arc_{i}",
                "question": f"Pick choice A for q{i}?",
                "choices": {"label": ["A", "B", "C", "D"], "text": ["yes", "no", "maybe", "none"]},
                "answerKey": "A",
            }
            for i in range(2)
        ]

        with tempfile.TemporaryDirectory() as td:
            # --- Part A: Uninterrupted N=4 vs Crash-after-2 + Resume on Qwen4 c2 ---
            ckpt_full = Path(td) / "q4_full.json"
            payload_full: dict[str, object] = {"meta": {"seed": 2026}, "sections": {}}
            observed_in_progress: list[dict[str, object]] = []

            def _save_full() -> None:
                c2_arm = (
                    payload_full.get("sections", {})  # type: ignore[union-attr]
                    .get("qwen4_c2", {})
                    .get("arms", {})
                    .get("dn_z_lt_01")
                )
                if isinstance(c2_arm, dict) and c2_arm.get("status") == "in_progress":
                    observed_in_progress.append(json.loads(json.dumps(c2_arm)))
                save_json_atomic(ckpt_full, payload_full)

            p3.run_qwen4_c2_section(
                q4_model,
                tok,
                chunks,
                payload_full,
                _save_full,
                gsm8k_n=4,
                gsm8k_max_tokens=2,
                seed=2026,
                check_baseline_floor=False,
                only_arms={"dn_z_lt_01"},
                gsm8k_problems=gsm_probs,
                checkpoint_every=2,
            )
            self.assertEqual(len(observed_in_progress), 1)
            mid_ckpt = observed_in_progress[0]
            self.assertEqual(mid_ckpt["gsm8k"]["total"], 2)  # type: ignore[index]
            self.assertIn("ppl", mid_ckpt)
            self.assertIn("mask_telemetry_ppl", mid_ckpt)
            self.assertGreater(
                mid_ckpt["mask_telemetry_gsm8k"]["deltanet"]["overall"]["total_channels"],  # type: ignore[index]
                0,
            )
            full_arm = payload_full["sections"]["qwen4_c2"]["arms"]["dn_z_lt_01"]  # type: ignore[index]

            # Crash-resume test: run baseline to 4, then crash dn_z_lt_01 after item 2 checkpoint
            ckpt_crash = Path(td) / "q4_crash.json"
            payload_crash: dict[str, object] = {"meta": {"seed": 2026}, "sections": {}}
            payload_crash["qwen4_baseline"] = json.loads(json.dumps(payload_full["qwen4_baseline"]))

            def _save_crash() -> None:
                save_json_atomic(ckpt_crash, payload_crash)

            import importlib

            mlx_gen_mod = importlib.import_module("mlx_lm.generate")
            orig_generate = mlx_gen_mod.generate
            call_counter = {"n": 0}

            def _flaky_generate(*args, **kwargs):
                call_counter["n"] += 1
                if call_counter["n"] == 3:
                    raise RuntimeError("Simulated power loss at item idx=2")
                return orig_generate(*args, **kwargs)

            with mock.patch.object(mlx_gen_mod, "generate", side_effect=_flaky_generate):
                with self.assertRaises(RuntimeError):
                    p3.run_qwen4_c2_section(
                        q4_model,
                        tok,
                        chunks,
                        payload_crash,
                        _save_crash,
                        gsm8k_n=4,
                        gsm8k_max_tokens=2,
                        seed=2026,
                        check_baseline_floor=False,
                        only_arms={"dn_z_lt_01"},
                        gsm8k_problems=gsm_probs,
                        checkpoint_every=2,
                    )

            disk_after_crash = json.loads(ckpt_crash.read_text(encoding="utf-8"))
            crashed_arm = disk_after_crash["sections"]["qwen4_c2"]["arms"]["dn_z_lt_01"]
            self.assertEqual(crashed_arm["status"], "in_progress")
            self.assertEqual(crashed_arm["gsm8k"]["total"], 2)
            self.assertIn("ppl", crashed_arm)
            self.assertIn("mask_telemetry_ppl", crashed_arm)
            # Inject known prior timings to prove elapsed_sec accumulation (prev + delta)
            crashed_arm["gsm8k"]["elapsed_sec"] = 12.5
            disk_after_crash["sections"]["qwen4_c2"]["elapsed_sec"] = 25.0

            def _save_resumed() -> None:
                save_json_atomic(ckpt_crash, disk_after_crash)

            # Resume from crashed disk checkpoint: MUST skip PPL and match full N=4 telemetry BIT-EXACTLY!
            with mock.patch.object(
                p3,
                "eval_domains_ppl_with_pos2",
                side_effect=AssertionError("Must skip redundant PPL on resume!"),
            ):
                p3.run_qwen4_c2_section(
                    q4_model,
                    tok,
                    chunks,
                    disk_after_crash,
                    _save_resumed,
                    gsm8k_n=4,
                    gsm8k_max_tokens=2,
                    seed=2026,
                    check_baseline_floor=False,
                    only_arms={"dn_z_lt_01"},
                    gsm8k_problems=gsm_probs,
                    checkpoint_every=2,
                )

            resumed_arm = disk_after_crash["sections"]["qwen4_c2"]["arms"]["dn_z_lt_01"]
            self.assertEqual(resumed_arm["status"], "complete")
            self.assertEqual(resumed_arm["gsm8k"]["records"], full_arm["gsm8k"]["records"])
            self.assertEqual(resumed_arm["mask_telemetry_gsm8k"], full_arm["mask_telemetry_gsm8k"])
            self.assertEqual(resumed_arm["mask_telemetry_ppl"], full_arm["mask_telemetry_ppl"])
            self.assertEqual(resumed_arm["vs_baseline"], full_arm["vs_baseline"])
            self.assertGreaterEqual(resumed_arm["gsm8k"]["elapsed_sec"], 12.5)
            self.assertGreaterEqual(disk_after_crash["sections"]["qwen4_c2"]["elapsed_sec"], 25.0)

            # --- Part B: Baseline, c1, c3a, and c3b checkpointing + PPL skip + field preservation ---
            ckpt_b = Path(td) / "q4_b.json"
            payload_b: dict[str, object] = {"meta": {"seed": 2026}, "sections": {}}
            seen_base_in_prog = {"count": 0}
            seen_c1_in_prog = {"count": 0}
            seen_c3a_in_prog = {"count": 0}
            seen_c3b_in_prog = {"count": 0}

            def _save_b() -> None:
                qb = payload_b.get("qwen4_baseline")
                if isinstance(qb, dict) and qb.get("status") == "in_progress":
                    self.assertIn("ppl", qb)
                    seen_base_in_prog["count"] += 1
                c1_a = payload_b.get("sections", {}).get("qwen4_c1", {}).get("arms", {}).get("qsa_L31_drop_rand5pct")  # type: ignore[union-attr]
                if isinstance(c1_a, dict) and c1_a.get("status") == "in_progress":
                    self.assertIn("ppl", c1_a)
                    self.assertIn("mask_telemetry_ppl", c1_a)
                    self.assertIn("mask_telemetry_gsm8k", c1_a)
                    seen_c1_in_prog["count"] += 1
                c3a_a = payload_b.get("sections", {}).get("qwen4_c3a", {}).get("arms", {}).get("ple_4kb_mean")  # type: ignore[union-attr]
                if isinstance(c3a_a, dict) and c3a_a.get("status") == "in_progress":
                    self.assertIn("ppl", c3a_a)
                    self.assertIn("post_ple_telemetry", c3a_a)
                    seen_c3a_in_prog["count"] += 1
                c3b_a = payload_b.get("sections", {}).get("qwen4_c3b", {}).get("arms", {}).get("ple_pos01_zero")  # type: ignore[union-attr]
                if isinstance(c3b_a, dict) and c3b_a.get("status") == "in_progress":
                    self.assertIn("ppl", c3b_a)
                    self.assertIn("stream_spikes", c3b_a)
                    self.assertIn("post_ple_telemetry", c3b_a)
                    seen_c3b_in_prog["count"] += 1
                save_json_atomic(ckpt_b, payload_b)

            p3.run_qwen4_c1_section(
                q4_model,
                tok,
                chunks,
                payload_b,
                _save_b,
                gsm8k_n=2,
                gsm8k_max_tokens=2,
                seed=2026,
                check_baseline_floor=False,
                only_arms={"qsa_L31_drop_rand5pct"},
                gsm8k_problems=gsm_probs,
                checkpoint_every=1,
            )
            p3.run_qwen4_c3a_section(
                q4_model,
                tok,
                chunks,
                payload_b,
                _save_b,
                gsm8k_n=2,
                gsm8k_max_tokens=2,
                seed=2026,
                check_baseline_floor=False,
                only_arms={"ple_4kb_mean"},
                gsm8k_problems=gsm_probs,
                checkpoint_every=1,
            )
            p3.run_qwen4_c3b_section(
                q4_model,
                tok,
                chunks,
                payload_b,
                _save_b,
                run_gsm8k=True,
                gsm8k_n=2,
                gsm8k_max_tokens=2,
                seed=2026,
                check_baseline_floor=False,
                only_arms={"ple_pos01_zero"},
                gsm8k_problems=gsm_probs,
                checkpoint_every=1,
            )
            self.assertGreaterEqual(seen_base_in_prog["count"], 1)
            self.assertGreaterEqual(seen_c1_in_prog["count"], 1)
            self.assertGreaterEqual(seen_c3a_in_prog["count"], 1)
            self.assertGreaterEqual(seen_c3b_in_prog["count"], 1)

            # Extend baseline + c1 + c3a + c3b from N=2 -> N=4: MUST skip PPL!
            payload_b["qwen4_baseline"]["gsm8k"]["elapsed_sec"] = 7.25  # type: ignore[index]
            payload_b["sections"]["qwen4_c1"]["elapsed_sec"] = 9.5  # type: ignore[index]
            with mock.patch.object(
                p3,
                "eval_domains_ppl_with_pos2",
                side_effect=AssertionError("Must skip redundant PPL on c1/c3a/c3b extension!"),
            ):
                p3.run_qwen4_c1_section(
                    q4_model,
                    tok,
                    chunks,
                    payload_b,
                    _save_b,
                    gsm8k_n=4,
                    gsm8k_max_tokens=2,
                    seed=2026,
                    check_baseline_floor=False,
                    only_arms={"qsa_L31_drop_rand5pct"},
                    gsm8k_problems=gsm_probs,
                    checkpoint_every=2,
                )
                p3.run_qwen4_c3a_section(
                    q4_model,
                    tok,
                    chunks,
                    payload_b,
                    _save_b,
                    gsm8k_n=4,
                    gsm8k_max_tokens=2,
                    seed=2026,
                    check_baseline_floor=False,
                    only_arms={"ple_4kb_mean"},
                    gsm8k_problems=gsm_probs,
                    checkpoint_every=2,
                )
                p3.run_qwen4_c3b_section(
                    q4_model,
                    tok,
                    chunks,
                    payload_b,
                    _save_b,
                    run_gsm8k=True,
                    gsm8k_n=4,
                    gsm8k_max_tokens=2,
                    seed=2026,
                    check_baseline_floor=False,
                    only_arms={"ple_pos01_zero"},
                    gsm8k_problems=gsm_probs,
                    checkpoint_every=2,
                )
            self.assertEqual(payload_b["qwen4_baseline"]["gsm8k"]["total"], 4)  # type: ignore[index]
            self.assertGreaterEqual(payload_b["qwen4_baseline"]["gsm8k"]["elapsed_sec"], 7.25)  # type: ignore[index]
            self.assertEqual(payload_b["sections"]["qwen4_c1"]["arms"]["qsa_L31_drop_rand5pct"]["gsm8k"]["total"], 4)  # type: ignore[index]
            self.assertGreaterEqual(payload_b["sections"]["qwen4_c1"]["elapsed_sec"], 9.5)  # type: ignore[index]
            self.assertEqual(payload_b["sections"]["qwen4_c3a"]["arms"]["ple_4kb_mean"]["gsm8k"]["total"], 4)  # type: ignore[index]
            self.assertEqual(payload_b["sections"]["qwen4_c3b"]["arms"]["ple_pos01_zero"]["gsm8k"]["total"], 4)  # type: ignore[index]

            # --- Part C: Qwen3.5 DN sweep, layer-skip h2h, separated telemetry, and extension ---
            ckpt_q35 = Path(td) / "q35_upg.json"
            payload_q35: dict[str, object] = {"meta": {"seed": 2026}, "sections": {}}

            def _save_q35() -> None:
                save_json_atomic(ckpt_q35, payload_q35)

            sec_q35 = p3.run_qwen35_p3_section(
                "synthetic/qwen35-4b-bf16",
                payload_q35,
                _save_q35,
                section_key="qwen35_4b_bf16",
                gsm8k_n=2,
                gsm8k_max_tokens=2,
                arc_n=2,
                seed=2026,
                model_and_tokenizer=(q35_model, tok),
                chunks_by_domain=chunks,
                gsm8k_problems=gsm_probs,
                arc_problems=arc_probs,
                check_baseline_floor=False,
                checkpoint_every=1,
            )
            # 1. Non-L0 DeltaNet 3-domain PPL skip sweep + spearman_deltanet
            self.assertIn("dn_all_layers_ppl_sweep", sec_q35)
            dn_sw = sec_q35["dn_all_layers_ppl_sweep"]
            self.assertEqual(sorted(dn_sw["skip_ppl_by_layer"].keys()), ["1", "2", "4", "5", "6"])
            self.assertIn("spearman_deltanet", dn_sw)
            self.assertEqual(dn_sw["spearman_deltanet"]["n_layers"], 5)
            self.assertIn("dn_abs_silu_z_mean", dn_sw["spearman_deltanet"]["correlations"])

            # 2. Layer-skip head_to_head pairs
            h2h = sec_q35["head_to_head"]
            self.assertIn("skip_attn_quiet_1_vs_open_1", h2h)
            for qi in (1, 2):
                for oi in (1, 2):
                    self.assertIn(f"skip_dn_quiet_{qi}_vs_open_{oi}", h2h)
                    self.assertIn("gsm8k", h2h[f"skip_dn_quiet_{qi}_vs_open_{oi}"])
                    self.assertIn("arc", h2h[f"skip_dn_quiet_{qi}_vs_open_{oi}"])

            # 3. Cleanly separated mask telemetry (PPL vs GSM8K vs ARC) + exact total sum
            dn_arm = sec_q35["arms"]["dn_abs_silu_z_lt_01"]
            t_ppl = dn_arm["mask_telemetry_ppl"]
            t_gsm = dn_arm["mask_telemetry_gsm8k"]
            t_arc = dn_arm["mask_telemetry_arc"]
            t_tot = dn_arm["mask_telemetry_total"]
            self.assertGreater(t_ppl["deltanet"]["overall"]["total_channels"], 0)
            self.assertGreater(t_gsm["deltanet"]["overall"]["total_channels"], 0)
            self.assertGreater(t_arc["deltanet"]["overall"]["total_channels"], 0)
            self.assertEqual(
                t_tot,
                p3._merge_mask_telemetry(p3._merge_mask_telemetry(t_ppl, t_gsm), t_arc),
            )
            self.assertIn("sigmoid_z_lt_thresh_count", t_gsm["deltanet"]["overall"])

            # 4. Extend dn_abs_silu_z_lt_01 from N=2 -> N=4: MUST skip PPL and ARC and merge GSM8K telemetry!
            prior_gsm_ch = t_gsm["deltanet"]["overall"]["total_channels"]
            q35_seen_in_prog = {"count": 0}

            def _save_q35_ext() -> None:
                a_cur = payload_q35["sections"]["qwen35_4b_bf16"]["arms"]["dn_abs_silu_z_lt_01"]  # type: ignore[index]
                if a_cur.get("status") == "in_progress":
                    self.assertIn("arc", a_cur)
                    self.assertIn("mask_telemetry_ppl", a_cur)
                    self.assertIn("mask_telemetry_arc", a_cur)
                    self.assertGreater(
                        a_cur["mask_telemetry_gsm8k"]["deltanet"]["overall"]["total_channels"],
                        prior_gsm_ch,
                    )
                    q35_seen_in_prog["count"] += 1
                save_json_atomic(ckpt_q35, payload_q35)

            with (
                mock.patch.object(
                    p3,
                    "eval_domains_ppl_with_pos2",
                    side_effect=AssertionError("Must skip PPL when extending Qwen3.5 arm!"),
                ),
                mock.patch.object(
                    p3,
                    "eval_arc_challenge_logprob",
                    side_effect=AssertionError("Must skip ARC when extending Qwen3.5 arm!"),
                ),
            ):
                p3.run_qwen35_p3_section(
                    "synthetic/qwen35-4b-bf16",
                    payload_q35,
                    _save_q35_ext,
                    section_key="qwen35_4b_bf16",
                    gsm8k_n=4,
                    gsm8k_max_tokens=2,
                    arc_n=2,
                    seed=2026,
                    model_and_tokenizer=(q35_model, tok),
                    chunks_by_domain=chunks,
                    gsm8k_problems=gsm_probs,
                    arc_problems=arc_probs,
                    check_baseline_floor=False,
                    only_arms={"dn_abs_silu_z_lt_01"},
                    checkpoint_every=1,
                )
            self.assertGreaterEqual(q35_seen_in_prog["count"], 1)
            dn_arm_ext = payload_q35["sections"]["qwen35_4b_bf16"]["arms"]["dn_abs_silu_z_lt_01"]  # type: ignore[index]
            self.assertEqual(dn_arm_ext["gsm8k"]["total"], 4)
            self.assertGreater(
                dn_arm_ext["mask_telemetry_gsm8k"]["deltanet"]["overall"]["total_channels"],
                prior_gsm_ch,
            )
            self.assertEqual(
                dn_arm_ext["mask_telemetry_total"],
                p3._merge_mask_telemetry(
                    p3._merge_mask_telemetry(
                        dn_arm_ext["mask_telemetry_ppl"], dn_arm_ext["mask_telemetry_gsm8k"]
                    ),
                    dn_arm_ext["mask_telemetry_arc"],
                ),
            )
            self.assertTrue(p3.all_metrics_finite(payload_q35))

    def test_qwen35_early_skip_mid_arc_crash_sweep_resume_and_n200_telemetry_freeze(self) -> None:
        q4_model = _make_tiny_qwen4(num_hidden_layers=8, hidden_size=64, vocab_size=128, seed=163)
        q35_model = _make_tiny_qwen35(
            num_hidden_layers=8, hidden_size=64, vocab_size=128, moe=False, bf16=True, seed=167
        )
        tok = _make_tiny_tokenizer(vocab_size=128)
        chunks = {
            "english": [[3, 5, 7, 9, 11, 13]],
            "math": [[4, 6, 8, 10, 12, 14]],
            "python": [[5, 8, 11, 14, 17, 20]],
        }
        gsm_probs = [
            {"question": f"What is {i} + {i}?", "answer": f"#### {2 * i}"}
            for i in range(1, 5)
        ]
        arc_probs = [
            {
                "id": f"arc_{i}",
                "question": f"Pick choice A for q{i}?",
                "choices": {"label": ["A", "B", "C", "D"], "text": ["yes", "no", "maybe", "none"]},
                "answerKey": "A",
            }
            for i in range(3)
        ]

        # 1. run_qwen35_p3_section MUST skip before mlx_load when 0 Qwen3.5 arms match --only-arms
        payload_skip: dict[str, object] = {"meta": {}, "sections": {}}
        with mock.patch("mlx_lm.load", side_effect=AssertionError("Must not call mlx_load!")):
            res_skip = p3.run_qwen35_p3_section(
                "mlx-community/Qwen3.5-4B-bf16",
                payload_skip,
                lambda: None,
                section_key="qwen35_4b_bf16",
                gsm8k_n=2,
                gsm8k_max_tokens=2,
                arc_n=2,
                only_arms={"qsa_L31_drop_rand5pct"},
            )
        self.assertEqual(res_skip, {})
        self.assertNotIn("qwen35_4b_bf16", payload_skip["sections"])  # type: ignore[operator]

        # 2. qwen4_arc matches qwen4_baseline alias instead of silently skipping
        payload_arc: dict[str, object] = {"meta": {}, "sections": {}}
        p3.run_qwen4_arc_section(
            q4_model,
            tok,
            chunks,
            payload_arc,
            lambda: None,
            arc_n=2,
            seed=2026,
            problems=arc_probs[:2],
            only_arms={"qwen4_baseline"},
        )
        self.assertIn("baseline", payload_arc["sections"]["qwen4_arc"]["arms"])  # type: ignore[index]

        # 3. Mid-ARC crash resume in run_qwen35_p3_section + mid-DN-sweep crash resume
        payload_q35: dict[str, object] = {"meta": {}, "sections": {}}
        orig_eval_arc = p3.eval_arc_challenge_logprob
        arc_calls = {"n": 0}

        def _flaky_arc(*args, **kwargs):
            arc_calls["n"] += 1
            if arc_calls["n"] == 2:
                raise RuntimeError("Simulated mid-ARC crash")
            return orig_eval_arc(*args, **kwargs)

        with mock.patch.object(p3, "eval_arc_challenge_logprob", side_effect=_flaky_arc):
            with self.assertRaises(RuntimeError):
                p3.run_qwen35_p3_section(
                    "synthetic/q35",
                    payload_q35,
                    lambda: None,
                    section_key="qwen35",
                    gsm8k_n=2,
                    gsm8k_max_tokens=2,
                    arc_n=2,
                    seed=2026,
                    model_and_tokenizer=(q35_model, tok),
                    chunks_by_domain=chunks,
                    gsm8k_problems=gsm_probs,
                    arc_problems=arc_probs[:2],
                    check_baseline_floor=False,
                    only_arms={"dn_abs_silu_z_lt_01"},
                )

        crashed_arm = payload_q35["sections"]["qwen35"]["arms"]["dn_abs_silu_z_lt_01"]  # type: ignore[index]
        self.assertEqual(crashed_arm["status"], "in_progress")
        self.assertEqual(crashed_arm["gsm8k"]["total"], 2)
        self.assertNotIn("arc", crashed_arm)

        with (
            mock.patch.object(p3, "eval_domains_ppl_with_pos2", side_effect=AssertionError("Skip PPL!")),
            mock.patch.object(p3, "eval_gsm8k_p3", side_effect=AssertionError("Skip GSM8K!")),
        ):
            p3.run_qwen35_p3_section(
                "synthetic/q35",
                payload_q35,
                lambda: None,
                section_key="qwen35",
                gsm8k_n=2,
                gsm8k_max_tokens=2,
                arc_n=2,
                seed=2026,
                model_and_tokenizer=(q35_model, tok),
                chunks_by_domain=chunks,
                gsm8k_problems=gsm_probs,
                arc_problems=arc_probs[:2],
                check_baseline_floor=False,
                only_arms={"dn_abs_silu_z_lt_01"},
            )
        done_arm = payload_q35["sections"]["qwen35"]["arms"]["dn_abs_silu_z_lt_01"]  # type: ignore[index]
        self.assertEqual(done_arm["status"], "complete")
        self.assertEqual(done_arm["arc"]["total"], 2)
        self.assertEqual(
            done_arm["mask_telemetry_total"],
            p3._merge_mask_telemetry(
                p3._merge_mask_telemetry(done_arm["mask_telemetry_ppl"], done_arm["mask_telemetry_gsm8k"]),
                done_arm["mask_telemetry_arc"],
            ),
        )

        # 4. Preserving prior gsm8k, arc, and head_to_head when resuming with arc_n=0 or gsm8k_n=0
        p3.run_qwen35_p3_section(
            "synthetic/q35",
            payload_q35,
            lambda: None,
            section_key="qwen35",
            gsm8k_n=2,
            gsm8k_max_tokens=2,
            arc_n=2,
            seed=2026,
            model_and_tokenizer=(q35_model, tok),
            chunks_by_domain=chunks,
            gsm8k_problems=gsm_probs,
            arc_problems=arc_probs[:2],
            check_baseline_floor=False,
            only_arms={"dn_abs_silu_rand_matched"},
        )
        p_arc0 = json.loads(json.dumps(payload_q35))
        p3.run_qwen35_p3_section(
            "synthetic/q35",
            p_arc0,
            lambda: None,
            section_key="qwen35",
            gsm8k_n=3,
            gsm8k_max_tokens=2,
            arc_n=0,
            seed=2026,
            model_and_tokenizer=(q35_model, tok),
            chunks_by_domain=chunks,
            gsm8k_problems=gsm_probs,
            arc_problems=arc_probs[:2],
            check_baseline_floor=False,
            only_arms={"dn_abs_silu_z_lt_01"},
        )
        self.assertEqual(
            set(p_arc0["sections"]["qwen35"]["head_to_head"]["dn_abs_silu_z_lt_01_vs_rand"].keys()),
            {"gsm8k", "arc"},
        )
        p_gsm0 = json.loads(json.dumps(payload_q35))
        p3.run_qwen35_p3_section(
            "synthetic/q35",
            p_gsm0,
            lambda: None,
            section_key="qwen35",
            gsm8k_n=0,
            gsm8k_max_tokens=2,
            arc_n=3,
            seed=2026,
            model_and_tokenizer=(q35_model, tok),
            chunks_by_domain=chunks,
            gsm8k_problems=gsm_probs,
            arc_problems=arc_probs,
            check_baseline_floor=False,
            only_arms={"dn_abs_silu_z_lt_01"},
        )
        self.assertEqual(p_gsm0["sections"]["qwen35"]["arms"]["dn_abs_silu_z_lt_01"]["gsm8k"]["total"], 2)
        self.assertEqual(
            set(p_gsm0["sections"]["qwen35"]["head_to_head"]["dn_abs_silu_z_lt_01_vs_rand"].keys()),
            {"gsm8k", "arc"},
        )

        # 5. Mid-DN-sweep crash resumes from remaining layers without rerunning completed sweep layers
        p_sw: dict[str, object] = {"meta": {}, "sections": {}}
        orig_eval_ppl = p3.eval_domains_ppl_with_pos2
        ppl_calls = {"n": 0}

        def _flaky_dn_sweep_ppl(*args, **kwargs):
            ppl_calls["n"] += 1
            # 1: baseline, 2: census, 3-4: attn sweep (L3, L7), 5: DN L1, 6: DN L2 -> crash on 7 (DN L4)
            if ppl_calls["n"] == 7:
                raise RuntimeError("Simulated mid-DN-sweep crash")
            return orig_eval_ppl(*args, **kwargs)

        with mock.patch.object(p3, "eval_domains_ppl_with_pos2", side_effect=_flaky_dn_sweep_ppl):
            with self.assertRaises(RuntimeError):
                p3.run_qwen35_p3_section(
                    "synthetic/q35",
                    p_sw,
                    lambda: None,
                    section_key="qwen35",
                    gsm8k_n=0,
                    arc_n=0,
                    seed=2026,
                    model_and_tokenizer=(q35_model, tok),
                    chunks_by_domain=chunks,
                    check_baseline_floor=False,
                )
        partial_dn_keys = sorted(
            p_sw["sections"]["qwen35"]["dn_all_layers_ppl_sweep"]["skip_ppl_by_layer"].keys()  # type: ignore[index]
        )
        self.assertEqual(partial_dn_keys, ["1", "2"])
        p3.run_qwen35_p3_section(
            "synthetic/q35",
            p_sw,
            lambda: None,
            section_key="qwen35",
            gsm8k_n=0,
            arc_n=0,
            seed=2026,
            model_and_tokenizer=(q35_model, tok),
            chunks_by_domain=chunks,
            check_baseline_floor=False,
        )
        full_dn_keys = sorted(
            p_sw["sections"]["qwen35"]["dn_all_layers_ppl_sweep"]["skip_ppl_by_layer"].keys()  # type: ignore[index]
        )
        self.assertEqual(full_dn_keys, ["1", "2", "4", "5", "6"])
        self.assertEqual(
            p_sw["sections"]["qwen35"]["dn_all_layers_ppl_sweep"]["spearman_deltanet"]["n_layers"],  # type: ignore[index]
            5,
        )

        # 6. Extending an N=200 completed c2 arm to N=201 freezes mask_telemetry_gsm8k_n200
        recs_200 = [{"idx": i, "gold": "2", "pred": "2", "ok": True} for i in range(200)]
        probs_201 = [{"question": f"What is {i}?", "answer": "#### 2"} for i in range(201)]
        fake_n200_tel = {
            "deltanet": {
                "overall": {
                    "mode": "dn_threshold",
                    "total_channels": 1000,
                    "real_lt_thresh_count": 218,
                    "dropped_count": 218,
                    "dropped_rand_count": 0,
                    "real_lt_thresh_frac": 0.218,
                    "dropped_frac": 0.218,
                    "dropped_rand_frac": 0.0,
                    "per_token_mismatch_count": 0,
                },
                "per_layer": {},
            }
        }
        p_ext: dict[str, object] = {
            "meta": {},
            "qwen4_baseline": {
                "status": "complete",
                "ppl": {
                    "english": {"ppl": 10.0, "pos_ge_2_ppl": 10.0},
                    "math": {"ppl": 2.0, "pos_ge_2_ppl": 2.0},
                    "python": {"ppl": 4.0, "pos_ge_2_ppl": 4.0},
                },
                "gsm8k": {
                    "correct": 201,
                    "total": 201,
                    "acc": 1.0,
                    "acc_pct": 100.0,
                    "elapsed_sec": 10.0,
                    "records": recs_200 + [{"idx": 200, "gold": "2", "pred": "2", "ok": True}],
                    "complete": True,
                },
            },
            "sections": {
                "qwen4_c2": {
                    "arms": {
                        "dn_z_lt_01": {
                            "status": "complete",
                            "config": {"deltanet_z_threshold": 0.1},
                            "ppl": {
                                "english": {"ppl": 10.0, "pos_ge_2_ppl": 10.0, "delta_ppl": 0.0},
                                "math": {"ppl": 2.0, "pos_ge_2_ppl": 2.0, "delta_ppl": 0.0},
                                "python": {"ppl": 4.0, "pos_ge_2_ppl": 4.0, "delta_ppl": 0.0},
                            },
                            "gsm8k": {
                                "correct": 200,
                                "total": 200,
                                "acc": 1.0,
                                "acc_pct": 100.0,
                                "elapsed_sec": 15.0,
                                "records": recs_200,
                                "complete": True,
                            },
                            "mask_telemetry_ppl": {},
                            "mask_telemetry_gsm8k": json.loads(json.dumps(fake_n200_tel)),
                        }
                    }
                }
            },
        }
        p3.run_qwen4_c2_section(
            q4_model,
            tok,
            chunks,
            p_ext,
            lambda: None,
            gsm8k_n=201,
            gsm8k_max_tokens=1,
            seed=2026,
            check_baseline_floor=False,
            only_arms={"dn_z_lt_01"},
            gsm8k_problems=probs_201,
            checkpoint_every=50,
        )
        ext_arm = p_ext["sections"]["qwen4_c2"]["arms"]["dn_z_lt_01"]  # type: ignore[index]
        self.assertEqual(ext_arm["gsm8k"]["total"], 201)
        self.assertEqual(ext_arm["mask_telemetry_gsm8k_n200"], fake_n200_tel)
        self.assertGreater(
            ext_arm["mask_telemetry_gsm8k"]["deltanet"]["overall"]["total_channels"],
            1000,
        )


if __name__ == "__main__":
    unittest.main()
