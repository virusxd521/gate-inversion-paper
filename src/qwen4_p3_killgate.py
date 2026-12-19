"""
Paper #2 (P3) Kill-Gate Harness: "When Closed Gates Matter Most: Selectivity and
Normalization Mechanisms of Gate Inversion in Hybrid LLMs".

Covers all 4 Paper #2 claims + Reviewer #2 Pre-Mortem controls with zero extra
dependencies, full hook reversibility, deterministic matched-sparsity controls,
and atomic per-arm checkpointing (`--resume`):

  1. Pure-Python Statistics & Correlation (`0` extra deps):
     - `mcnemar_exact_paired(base_ok, arm_ok)`: exact two-sided binomial p-value
       (`math.comb` + `math.ldexp` for `b+c <= 1000`, log-space `lgamma` for large `b+c`).
     - `paired_bootstrap_ci(base_ok, arm_ok, n_resamples=10000, seed=20261214)`:
       deterministic paired bootstrap mean delta (pp), 95%/99% CIs, symmetric empirical p.
     - `spearman_rank_corr(x, y, n_perm=10000, seed=20261214)`: exact average-tie
       Spearman rho + exact/Monte-Carlo permutation two-sided p-value.
     - `gini_coefficient(arr)`: exact Gini selectivity statistic.
     - `all_metrics_finite(obj)` / `collect_non_finite_paths(obj)`.

  2. Extended Reversible Qwen4 Hooks (`P3HookContext`, subclassing `ModelHookContext`):
     - Exact per-token matched-sparsity random channel masks (`qsa_rand_matched_thresh`,
       `deltanet_rand_matched_thresh`) via collision-free bijective uint32 hash permutation
       seeded per `(seed, item_idx, layer_idx, call_step, token_pos)` + live parity telemetry.
     - Exact per-token pre-gate magnitude-matched channel masks (`qsa_pregate_mag_matched_thresh`,
       `deltanet_pregate_mag_matched_thresh`) dropping the `k_zero` smallest `|pre_gate_out|`
       channels.
     - Top-fraction widest-open gate ablation (`qsa_drop_top_frac`, e.g. `0.05` on `L31` sniper proof).
     - `4 KB` PLE controls (`ple_zero_table_mode`): `ple_4kb_mean` (empirical Eng chunk 0 mean),
       `ple_4kb_table_mean` (data-free uniform table row sample, 0 text leakage),
       `ple_4kb_rand_norm_matched` (exact `RMS`-matched random direction), plus direct
       algebraic-theorem control `ple_mode="ple_gate_respecting_norm"`
       (`gate_sig * norm_conv(value)` instead of `norm_conv(gate_sig * value)`).
     - `pos=0/1` boundary PLE ablations (`ple_pos01_zero`, `ple_pos01_cap_gate`) tracking
       exact sequence offset across prefill and autoregressive decode (`pos >= 2` bit-exact
       untouched) + `L0..39` 4-stream spike telemetry (`capture_stream_spikes=True`) +
       `pos >= 2` PPL alongside full PPL.
     - Passive full-stack gate census (`passive_gate_census=True`): per-layer `gate_mean`,
       `frac_lt_01`, `p99/mean`, `std/mean`, `gini`, ShortGPT Block Influence (`1 - cos_in_out`),
       and `attn_delta_ratio`.

  3. Evaluators:
     - `eval_domains_ppl_with_pos2`: exact Pass-1/Pass-2 parity full PPL + `pos >= 2` PPL +
       `pos01` NLL (with safe `PrefillPLECache` support when PLE embedding is unmodified).
     - `eval_gsm8k_p3`: greedy GSM8K (`enable_thinking=False`, `sampler=None`,
       `cache_limit_bytes=2 GiB`, `reset_state` + `mx.clear_cache()` per item, live `[i/N]`
       flushed progress, supports `N=200` and seamless `200 -> 500` extension).
     - `build_niah_trials`, `grade_niah_response`, `eval_niah_greedy`: deterministic
       `120`-trial `1k/4k/8k` NIAH (`60` single-key + `60` 2-key distractor across 5 depths
       `{0.1, 0.3, 0.5, 0.7, 0.9}`, unique non-repeating prose filler, exact token budget
       within `+-32` tok, `prefill_step_size=512`, `max_tokens=32`, greedy).
     - `eval_arc_challenge_logprob`: fast zero-decode 4-choice log-likelihood (`N=200`,
       1 prefill pass/item, paired McNemar ready).

  4. Claim 4 Cross-Model Replication (`Qwen35HookContext`, `select_qwen35_extreme_layers`,
     `run_qwen35_p3_section`):
     - Clean reversible hooks for BOTH MoE (`Qwen3.5-35B-A3B-4bit`) and dense BF16
       (`Qwen3.5-4B`) `mlx_lm.models.qwen3_5.Model` (`model.model.language_model.layers`,
       `layer.is_linear`, `Qwen3NextAttention`, `Qwen3NextRMSNormGated`).
     - PRIMARY DeltaNet denoising on `|silu(z)| < 0.1` (`dn_abs_silu_z_threshold`) +
       exact matched-sparsity random (`dn_abs_silu_rand_matched_thresh`) + pre-gate magnitude
       (`dn_abs_silu_pregate_mag_matched_thresh`); SECONDARY comparison on `sigmoid(z) < 0.1`
       (`dn_sigmoid_z_threshold`, preserving `nn.silu(z)` on surviving channels) + matched random.
     - Passive gate census + all-Attention-layer PPL skip sweep (Spearman rho) + automatic
       zero-cherry-picking top-2 quietest & top-2 widest-open Attention & DeltaNet layer skips
       (`KVCache` updated cleanly on `fa_idx`, `ArraysCache` advanced cleanly on DeltaNet skips).

HARD CONSTRAINTS RESPECTED:
  - Never modifies any existing file in `src/` or `tests/` or any SHA-256 pinned file.
  - Zero extra pip packages; never patches `mlx_lm` site-packages.
"""

from __future__ import annotations

import argparse
import copy
import gc
import itertools
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Collection, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# Ensure local src/ is importable whether invoked as script or imported by tests
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from mlx_lm.layers.attention import scaled_dot_product_attention

from qwen4_combined_stack_test import (
    PrefillPLECache,
    ZeroTablePLEEmbedding,
    _maybe_wired_limit,
    advise_ple_mmaps,
    eval_domains_ppl_detailed,
    prepopulate_ple_cache_before_load,
)
from qwen4_pass2_common import (
    CACHE_LIMIT_BYTES,
    DELTANET_LAYERS,
    PASS1_BASELINES,
    QSA_LAYERS,
    RESULTS_DIR,
    ModelHookContext,
    build_pinned_domain_chunks,
    clear_mem,
    close_qwen4_ple,
    compute_post_ple_stream_metrics,
    eval_domains_ppl,
    extract_gsm8k_num,
    load_qwen4_pass2,
    make_deterministic_derangement,
    save_json_atomic,
)
from qwen4_setup_probe import REPO_ID, build_tensor_catalog, resolve_local_snapshot

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_OUT_PATH: Path = RESULTS_DIR / "qwen4_p3_killgate.json"
DEFAULT_SEED: int = 20261214
DEFAULT_QWEN35_MODEL_ID: str = "mlx-community/Qwen3.5-35B-A3B-4bit"
DEFAULT_NIAH_LENGTHS: tuple[int, ...] = (1024, 4096, 8192)
DEFAULT_NIAH_DEPTHS: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9)
DEFAULT_THRESH_SWEEP: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5)
ALL_SECTIONS: tuple[str, ...] = (
    "qwen4_c1",
    "qwen4_c2",
    "qwen4_c3a",
    "qwen4_c3b",
    "qwen4_niah",
    "qwen4_arc",
    "qwen35",
)
QWEN4_SECTIONS: frozenset[str] = frozenset(
    {"qwen4_c1", "qwen4_c2", "qwen4_c3a", "qwen4_c3b", "qwen4_niah", "qwen4_arc"}
)
BASELINE_ARM_ALIASES: frozenset[str] = frozenset({"baseline", "qwen4_baseline"})
QWEN4_SECTION_ARM_NAMES: dict[str, tuple[str, ...]] = {
    "qwen4_c1": (
        "baseline",
        "skip_qsa_L31",
        "skip_qsa_L19",
        "skip_qsa_L35",
        "skip_qsa_L27",
        "skip_qsa_L39",
        "skip_dn_L37",
        "skip_dn_L36",
        "qsa_L31_drop_lt_01",
        "qsa_L31_drop_top5pct",
        "qsa_L31_drop_rand5pct",
    ),
    "qwen4_c2": (
        "dn_z_lt_01",
        "dn_rand_matched",
        "dn_pregate_mag_matched",
        "qsa_gate_lt_01",
        "qsa_rand_matched",
        "qsa_pregate_mag_matched",
    ),
    "qwen4_c3a": (
        "no_ple",
        "ple_4kb_mean",
        "ple_4kb_table_mean",
        "ple_4kb_rand_norm_matched",
        "ple_gate_respecting_norm",
        "shuffled_ngram_emb",
    ),
    "qwen4_c3b": (
        "baseline_spikes",
        "ple_pos01_zero",
        "ple_pos01_cap_gate",
    ),
    "qwen4_niah": (
        "baseline",
        "skip_qsa_L31",
        "skip_qsa_L19",
        "skip_qsa_L35",
        "dn_z_lt_01",
        "dn_rand_matched",
        "qsa_gate_lt_01",
        "qsa_rand_matched",
    ),
    "qwen4_arc": (
        "baseline",
        "skip_qsa_L31",
        "skip_qsa_L19",
        "skip_qsa_L35",
        "skip_qsa_L27",
        "skip_qsa_L39",
        "skip_dn_L37",
        "skip_dn_L36",
        "qsa_L31_drop_lt_01",
        "qsa_L31_drop_top5pct",
        "qsa_L31_drop_rand5pct",
        "dn_z_lt_01",
        "dn_rand_matched",
        "dn_pregate_mag_matched",
        "qsa_gate_lt_01",
        "qsa_rand_matched",
        "qsa_pregate_mag_matched",
        "no_ple",
        "ple_4kb_mean",
        "ple_4kb_table_mean",
        "ple_4kb_rand_norm_matched",
        "ple_gate_respecting_norm",
        "shuffled_ngram_emb",
    ),
}
QWEN35_STATIC_ARM_NAMES: tuple[str, ...] = (
    "baseline",
    "dn_abs_silu_z_lt_01",
    "dn_abs_silu_rand_matched",
    "dn_abs_silu_pregate_mag_matched",
    "dn_sigmoid_z_lt_01",
    "dn_rand_matched",
    "attn_gate_lt_01",
    "attn_rand_matched",
    "attn_pregate_mag_matched",
)
_QWEN35_DYNAMIC_ARM_RE = re.compile(
    r"^skip_(?:attn|dn)_(?:quiet|open)_[1-9]\d*_L(?:0|[1-9]\d*)$"
)

_HIST_BINS: int = 1000
_SILU_HIST_MAX: float = 5.0


# ---------------------------------------------------------------------------
# 1. Pure-Python Statistics, Correlation & Numeric Sanity (0 Extra Deps)
# ---------------------------------------------------------------------------
def collect_non_finite_paths(obj: Any, path: str = "$") -> list[str]:
    """Recursively return JSON paths of any NaN/Inf floats, arrays, or stringified NaN/Inf."""
    bad: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(collect_non_finite_paths(v, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad.extend(collect_non_finite_paths(v, f"{path}[{i}]"))
    elif isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.floating) and not np.all(np.isfinite(obj)):
            bad.append(f"{path}=<non-finite ndarray shape={obj.shape}>")
    elif isinstance(obj, mx.array):
        arr = np.array(obj)
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            bad.append(f"{path}=<non-finite mx.array shape={obj.shape}>")
    elif isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            bad.append(f"{path}={obj!r}")
    elif isinstance(obj, str) and obj.strip().lower() in (
        "nan",
        "+nan",
        "-nan",
        "inf",
        "+inf",
        "-inf",
        "infinity",
        "+infinity",
        "-infinity",
    ):
        bad.append(f"{path}={obj!r}")
    return bad


def all_metrics_finite(obj: Any) -> bool:
    """Return True iff every numeric metric nested inside `obj` is finite."""
    return len(collect_non_finite_paths(obj)) == 0


def _binom_two_sided_exact(k_min: int, n_disc: int) -> float:
    """
    Exact two-sided Binomial(n_disc, 0.5) p-value:
        min(1.0, 2 * sum_{k=0}^{k_min} C(n_disc, k) / 2^n_disc).
    Uses exact integer `math.comb` + `math.ldexp` for `n_disc <= 1000` and
    overflow-safe log-space `math.lgamma` + log-sum-exp for `n_disc > 1000`.
    """
    if n_disc <= 0:
        return 1.0
    if k_min < 0:
        return 0.0
    if k_min * 2 >= n_disc:
        return 1.0

    if n_disc <= 1000:
        num = 0
        for k in range(k_min + 1):
            num += math.comb(n_disc, k)
        # num < 2^1000 < 2^1024 so float(num) never overflows IEEE-754 float64
        p_tail = math.ldexp(float(num), -n_disc)
        return min(1.0, 2.0 * p_tail)

    # Large n_disc > 1000: overflow-safe log-space sum via lgamma
    log_n_fact = math.lgamma(n_disc + 1)
    log_2_n = n_disc * math.log(2.0)
    log_terms = [
        log_n_fact - math.lgamma(k + 1) - math.lgamma(n_disc - k + 1) - log_2_n
        for k in range(k_min + 1)
    ]
    max_lt = max(log_terms)
    if max_lt < -745.0:
        return 0.0
    tail = math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)
    return min(1.0, 2.0 * tail)


def mcnemar_exact_paired(
    base_ok: Sequence[bool | int],
    arm_ok: Sequence[bool | int],
) -> dict[str, Any]:
    """
    Exact two-sided paired McNemar test on aligned binary outcomes.
    Contingency table:
      - n00: base=0, arm=0
      - n01 (c): base=0, arm=1 (arm wins)
      - n10 (b): base=1, arm=0 (base wins)
      - n11: base=1, arm=1
    """
    if len(base_ok) != len(arm_ok):
        raise ValueError(
            f"Paired lengths differ: len(base_ok)={len(base_ok)} != len(arm_ok)={len(arm_ok)}"
        )
    n = len(base_ok)
    n00 = n01 = n10 = n11 = 0
    for bo, ao in zip(base_ok, arm_ok):
        b_v = bool(bo)
        a_v = bool(ao)
        if b_v and a_v:
            n11 += 1
        elif b_v and not a_v:
            n10 += 1
        elif (not b_v) and a_v:
            n01 += 1
        else:
            n00 += 1

    b = n10
    c = n01
    n_disc = b + c
    p_val = _binom_two_sided_exact(min(b, c), n_disc)
    base_acc = (n10 + n11) / max(1, n)
    arm_acc = (n01 + n11) / max(1, n)
    delta_pp = 100.0 * (arm_acc - base_acc)

    return {
        "n": n,
        "n00": n00,
        "n01": n01,
        "n10": n10,
        "n11": n11,
        "b": b,
        "c": c,
        "discordant": n_disc,
        "base_acc": round(base_acc, 6),
        "arm_acc": round(arm_acc, 6),
        "delta_pp": round(delta_pp, 4),
        "p_value": float(p_val),
    }


def paired_bootstrap_ci(
    base_ok: Sequence[bool | int],
    arm_ok: Sequence[bool | int],
    *,
    n_resamples: int = 10000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """
    Deterministic paired bootstrap of accuracy delta (arm - base, in percentage points)
    with 95% and 99% percentile CIs and symmetric two-sided empirical p-value.
    """
    if len(base_ok) != len(arm_ok):
        raise ValueError(
            f"Paired lengths differ: len(base_ok)={len(base_ok)} != len(arm_ok)={len(arm_ok)}"
        )
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")

    n = len(base_ok)
    if n == 0:
        return {
            "n": 0,
            "n_resamples": int(n_resamples),
            "seed": int(seed),
            "mean_delta_pp": 0.0,
            "boot_mean_delta_pp": 0.0,
            "std_err_pp": 0.0,
            "ci95_pp": [0.0, 0.0],
            "ci99_pp": [0.0, 0.0],
            "p_value": 1.0,
        }

    base_arr = np.fromiter((1.0 if bool(x) else 0.0 for x in base_ok), dtype=np.float64, count=n)
    arm_arr = np.fromiter((1.0 if bool(x) else 0.0 for x in arm_ok), dtype=np.float64, count=n)
    diffs = (arm_arr - base_arr) * 100.0  # per-item delta in percentage points
    obs_delta_pp = float(np.mean(diffs))

    rng = np.random.default_rng(int(seed))
    boot_deltas = np.empty(int(n_resamples), dtype=np.float64)
    chunk = 2000
    pos = 0
    while pos < n_resamples:
        cur = min(chunk, n_resamples - pos)
        idx = rng.integers(0, n, size=(cur, n))
        boot_deltas[pos : pos + cur] = diffs[idx].mean(axis=1)
        pos += cur

    ci95_lo, ci95_hi = np.percentile(boot_deltas, [2.5, 97.5])
    ci99_lo, ci99_hi = np.percentile(boot_deltas, [0.5, 99.5])

    # Symmetric two-sided empirical p-value against H0: delta = 0
    p_ge = (int(np.sum(boot_deltas >= 0.0)) + 1) / (n_resamples + 1)
    p_le = (int(np.sum(boot_deltas <= 0.0)) + 1) / (n_resamples + 1)
    p_two_sided = min(1.0, 2.0 * min(p_ge, p_le))

    std_err = float(np.std(boot_deltas, ddof=1)) if n_resamples > 1 else 0.0
    return {
        "n": n,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "mean_delta_pp": round(obs_delta_pp, 4),
        "boot_mean_delta_pp": round(float(np.mean(boot_deltas)), 4),
        "std_err_pp": round(std_err, 4),
        "ci95_pp": [round(float(ci95_lo), 4), round(float(ci95_hi), 4)],
        "ci99_pp": [round(float(ci99_lo), 4), round(float(ci99_hi), 4)],
        "p_value": float(p_two_sided),
    }


def _detect_record_id_key(records: Sequence[dict[str, Any]]) -> str | None:
    if not records:
        return None
    for key in ("idx", "trial_idx"):
        present = sum(1 for r in records if key in r)
        if present == len(records):
            return key
        if present > 0:
            raise ValueError(
                f"Inconsistent record ID key {key!r}: present in {present}/{len(records)} records"
            )
    return None


def _align_paired_outcomes(
    base_records: Sequence[dict[str, Any]],
    arm_records: Sequence[dict[str, Any]],
) -> tuple[list[bool], list[bool]]:
    """
    Align two evaluation record lists on exact matching item ID (`idx` or `trial_idx`)
    for safe mixed-N pairing (e.g., N=500 vs N=200 shared prefix -> exact min(len_a, len_b)).
    Falls back to positional slicing only when neither sequence carries item IDs.
    """
    if not base_records or not arm_records:
        return [], []

    base_key = _detect_record_id_key(base_records)
    arm_key = _detect_record_id_key(arm_records)

    if base_key is None and arm_key is None:
        n_min = min(len(base_records), len(arm_records))
        return (
            [bool(r["ok"]) for r in base_records[:n_min]],
            [bool(r["ok"]) for r in arm_records[:n_min]],
        )

    if base_key != arm_key:
        raise ValueError(
            f"Record ID key mismatch between base ({base_key!r}) and arm ({arm_key!r})"
        )

    id_key = base_key
    assert id_key is not None

    base_seen: set[Any] = set()
    for r in base_records:
        rid = r[id_key]
        if rid in base_seen:
            raise ValueError(f"Duplicate {id_key}={rid!r} in base_records")
        base_seen.add(rid)

    arm_by_id: dict[Any, bool] = {}
    for r in arm_records:
        rid = r[id_key]
        if rid in arm_by_id:
            raise ValueError(f"Duplicate {id_key}={rid!r} in arm_records")
        arm_by_id[rid] = bool(r["ok"])

    expected_n = min(len(base_records), len(arm_records))
    base_ok: list[bool] = []
    arm_ok: list[bool] = []
    for r in base_records:
        rid = r[id_key]
        if rid in arm_by_id:
            base_ok.append(bool(r["ok"]))
            arm_ok.append(arm_by_id[rid])

    if len(base_ok) != expected_n:
        raise ValueError(
            f"Shared-prefix {id_key} pairing failed: matched {len(base_ok)} items, "
            f"expected min(len_base={len(base_records)}, len_arm={len(arm_records)})={expected_n}"
        )
    return base_ok, arm_ok


def paired_eval_stats(
    base_records: Sequence[dict[str, Any]],
    arm_records: Sequence[dict[str, Any]],
    *,
    n_resamples: int = 10000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute paired McNemar + bootstrap stats on exact-ID-aligned record lists (`r['ok']`)."""
    base_ok, arm_ok = _align_paired_outcomes(base_records, arm_records)
    mcn = mcnemar_exact_paired(base_ok, arm_ok)
    boot = paired_bootstrap_ci(base_ok, arm_ok, n_resamples=n_resamples, seed=seed)
    return {
        "mcnemar": mcn,
        "bootstrap": boot,
        "borderline_expand_to_500": bool(0.01 <= mcn["p_value"] < 0.05),
    }


def _rankdata_average(values: np.ndarray) -> np.ndarray:
    """Average-tie ranking (1-based, identical to `scipy.stats.rankdata(v, method='average')`)."""
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rank_corr(
    x: Sequence[float],
    y: Sequence[float],
    *,
    n_perm: int = 10000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """
    Pure-Python/NumPy exact average-tie Spearman rank correlation rho with
    two-sided permutation p-value (exact enumeration for n <= 7, deterministic
    vectorized Monte Carlo `n_perm` for n >= 8).
    """
    if len(x) != len(y):
        raise ValueError(f"Length mismatch: len(x)={len(x)} != len(y)={len(y)}")
    n = len(x)
    if n < 2:
        return {"n": n, "rho": 0.0, "p_value": 1.0, "method": "degenerate", "n_perm": 0}

    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    rx = _rankdata_average(xa)
    ry = _rankdata_average(ya)
    rx_c = rx - np.mean(rx)
    ry_c = ry - np.mean(ry)
    dx = float(np.sqrt(np.sum(rx_c * rx_c)))
    dy = float(np.sqrt(np.sum(ry_c * ry_c)))
    if dx <= 1e-12 or dy <= 1e-12:
        return {"n": n, "rho": 0.0, "p_value": 1.0, "method": "constant", "n_perm": 0}

    ux = rx_c / dx
    uy = ry_c / dy
    rho_obs = float(np.clip(np.dot(ux, uy), -1.0, 1.0))
    abs_obs = abs(rho_obs) - 1e-12

    if n <= 7:
        total = 0
        ge = 0
        for perm in itertools.permutations(range(n)):
            r_p = float(np.dot(ux, uy[list(perm)]))
            if abs(r_p) >= abs_obs:
                ge += 1
            total += 1
        p_val = ge / max(1, total)
        return {
            "n": n,
            "rho": round(rho_obs, 6),
            "p_value": float(p_val),
            "method": "exact_permutation",
            "n_perm": total,
        }

    rng = np.random.default_rng(int(seed))
    ge = 0
    chunk = 2000
    done = 0
    while done < n_perm:
        cur = min(chunk, n_perm - done)
        # Batched random permutations via argsort of random uniforms
        keys = rng.random((cur, n))
        perms = np.argsort(keys, axis=1)
        rhos = uy[perms] @ ux
        ge += int(np.sum(np.abs(rhos) >= abs_obs))
        done += cur
    p_val = (ge + 1) / (n_perm + 1)
    return {
        "n": n,
        "rho": round(rho_obs, 6),
        "p_value": float(p_val),
        "method": "mc_permutation",
        "n_perm": int(n_perm),
    }


def gini_coefficient(arr: np.ndarray) -> float:
    """Exact Gini coefficient for a non-negative 1D/ND numeric array."""
    x = np.sort(np.abs(np.asarray(arr, dtype=np.float64)).ravel())
    n = x.size
    if n == 0:
        return 0.0
    total = float(np.sum(x))
    if total <= 1e-12:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    g = (2.0 * float(np.sum(idx * x)) / (n * total)) - (n + 1.0) / n
    return float(max(0.0, min(1.0, g)))


class _GateDistributionAccumulator:
    """
    O(1)-memory streaming accumulator for gate selectivity statistics:
    exact `mean`, `std`, `frac_lt_01`, plus histogram-backed `p99`,
    `p99_over_mean`, `std_over_mean`, and `gini`.
    """

    def __init__(self, *, hist_max: float = 1.0, n_bins: int = _HIST_BINS):
        self.hist_max = float(hist_max)
        self.n_bins = int(n_bins)
        self.total: int = 0
        self.sum_v: float = 0.0
        self.sum_sq: float = 0.0
        self.lt_01: int = 0
        self.hist = np.zeros(self.n_bins, dtype=np.int64)
        self.overflow_samples: list[float] = []

    def update(self, arr_f32: np.ndarray) -> None:
        v = np.abs(arr_f32.astype(np.float64, copy=False)).ravel()
        if v.size == 0:
            return
        self.total += int(v.size)
        self.sum_v += float(np.sum(v))
        self.sum_sq += float(np.sum(v * v))
        self.lt_01 += int(np.sum(v < 0.1))

        in_range = v <= self.hist_max
        if np.all(in_range):
            bins = np.floor((v / self.hist_max) * self.n_bins).astype(np.int64)
            bins = np.clip(bins, 0, self.n_bins - 1)
            self.hist += np.bincount(bins, minlength=self.n_bins)
        else:
            v_in = v[in_range]
            if v_in.size > 0:
                bins = np.floor((v_in / self.hist_max) * self.n_bins).astype(np.int64)
                bins = np.clip(bins, 0, self.n_bins - 1)
                self.hist += np.bincount(bins, minlength=self.n_bins)
            v_over = v[~in_range]
            # Keep bounded high-tail values sorted-ready (cap at 16384 deterministic stride)
            if v_over.size > 4096:
                stride = max(1, v_over.size // 4096)
                v_over = v_over[::stride]
            self.overflow_samples.extend(v_over.tolist())
            if len(self.overflow_samples) > 16384:
                self.overflow_samples = self.overflow_samples[::2]

    def summarize(self) -> dict[str, float]:
        if self.total == 0:
            return {
                "mean": 0.0,
                "std": 0.0,
                "frac_lt_01": 0.0,
                "p99": 0.0,
                "p99_over_mean": 0.0,
                "std_over_mean": 0.0,
                "gini": 0.0,
                "total": 0,
            }
        mean_v = self.sum_v / self.total
        var_v = max(0.0, (self.sum_sq / self.total) - mean_v * mean_v)
        std_v = math.sqrt(var_v)
        frac_lt_01 = self.lt_01 / self.total

        # p99 from histogram + overflow
        hist_total = int(np.sum(self.hist))
        over_count = self.total - hist_total
        target_rank = 0.99 * self.total
        if over_count > 0 and target_rank > hist_total and self.overflow_samples:
            q_over = max(0.0, min(1.0, (target_rank - hist_total) / max(1, over_count)))
            p99_v = float(np.quantile(np.asarray(self.overflow_samples, dtype=np.float64), q_over))
        else:
            cdf = np.cumsum(self.hist)
            idx = int(np.searchsorted(cdf, target_rank, side="left"))
            idx = min(max(idx, 0), self.n_bins - 1)
            p99_v = (idx + 0.5) * (self.hist_max / self.n_bins)

        # Gini from histogram bin centers (+ overflow mean bucket if any)
        centers = (np.arange(self.n_bins, dtype=np.float64) + 0.5) * (self.hist_max / self.n_bins)
        counts = self.hist.astype(np.float64)
        if over_count > 0 and self.overflow_samples:
            centers = np.append(centers, float(np.mean(self.overflow_samples)))
            counts = np.append(counts, float(over_count))
        n_tot = float(np.sum(counts))
        w_sum = float(np.sum(counts * centers))
        if n_tot > 0 and w_sum > 1e-12:
            # Exact grouped Gini: (1 / (n^2 * mu)) * sum_i c_i * y_i * (2 * cum_before_i + c_i - n)
            cum_after = np.cumsum(counts)
            cum_before = cum_after - counts
            mid_rank = cum_before + 0.5 * counts
            gini_v = float((2.0 * np.sum(counts * centers * mid_rank) / (n_tot * w_sum)) - 1.0)
            gini_v = max(0.0, min(1.0, gini_v))
        else:
            gini_v = 0.0

        return {
            "mean": round(mean_v, 6),
            "std": round(std_v, 6),
            "frac_lt_01": round(frac_lt_01, 6),
            "p99": round(p99_v, 6),
            "p99_over_mean": round(p99_v / max(mean_v, 1e-8), 4),
            "std_over_mean": round(std_v / max(mean_v, 1e-8), 4),
            "gini": round(gini_v, 6),
            "total": int(self.total),
        }


# ---------------------------------------------------------------------------
# 2. Pure-MLX Exact Matched-Sparsity & Top-Fraction Channel Masks
# ---------------------------------------------------------------------------
def _mix_u32(v: mx.array) -> mx.array:
    """Bijective 32-bit Murmur3/splitmix32 finalizer on uint32 arrays."""
    u32 = mx.uint32
    v = (v ^ (v >> mx.array(16, dtype=u32))) * mx.array(0x7FEB352D, dtype=u32)
    v = (v ^ (v >> mx.array(15, dtype=u32))) * mx.array(0x846CA68B, dtype=u32)
    return v ^ (v >> mx.array(16, dtype=u32))


def make_matched_random_channel_mask(
    k_zero: mx.array,
    num_channels: int,
    *,
    seed: int = DEFAULT_SEED,
    item_idx: int = 0,
    layer_idx: int = 0,
    call_step: int = 0,
    pos_offset: int | mx.array = 0,
) -> mx.array:
    """
    Generate a boolean drop mask of shape `(B, S, num_channels)` that drops
    EXACTLY `k_zero[b, s]` uniformly random channels per `(b, s)` token:
      - Zero collisions: applies a strict bijection on `uint32` to `c in 0..C-1`.
      - 100% deterministic for fixed `(seed, item_idx, layer_idx, call_step, pos_offset)`.
      - 100% independent of gate locations (depends on gates ONLY through `k_zero`).
      - Zero bias across channels.
    """
    B, S = int(k_zero.shape[0]), int(k_zero.shape[1])
    C = int(num_channels)
    if C <= 0:
        return mx.zeros((B, S, 0), dtype=mx.bool_)

    u32 = mx.uint32
    b_idx = mx.arange(B, dtype=u32)[:, None]  # (B, 1)
    if isinstance(pos_offset, mx.array):
        if pos_offset.size == 1:
            pos_base = mx.broadcast_to(pos_offset.reshape(1, 1).astype(u32), (B, 1))
        else:
            pos_base = pos_offset.reshape(B, 1).astype(u32)
    else:
        pos_base = mx.array(int(pos_offset) & 0xFFFFFFFF, dtype=u32)
    tok_pos = pos_base + mx.arange(S, dtype=u32)[None, :]  # (B, S)

    base_scalar = (
        (((int(seed) & 0xFFFFFFFF) * 0x9E3779B1) & 0xFFFFFFFF)
        ^ (((int(item_idx) & 0xFFFFFFFF) * 0x85EBCA6B) & 0xFFFFFFFF)
        ^ (((int(layer_idx) & 0xFFFFFFFF) * 0xC2B2AE35) & 0xFFFFFFFF)
        ^ (((int(call_step) & 0xFFFFFFFF) * 0x27D4EB2F) & 0xFFFFFFFF)
    ) & 0xFFFFFFFF

    key1 = _mix_u32(
        mx.array(base_scalar, dtype=u32)
        ^ (tok_pos * mx.array(0x9E3779B1, dtype=u32))
        ^ (b_idx * mx.array(0x165667B1, dtype=u32))
    )[..., None]  # (B, S, 1)

    key2 = _mix_u32(
        key1[..., 0]
        ^ mx.array(0x9E3779B9, dtype=u32)
        ^ (tok_pos * mx.array(0x85EBCA6B, dtype=u32))
        ^ (b_idx * mx.array(0x85EBCA77, dtype=u32))
    )[..., None]  # (B, S, 1)

    c_idx = mx.arange(C, dtype=u32)[None, None, :]  # (1, 1, C)
    # Every step below is a bijection mod 2^32 in c_idx => strictly distinct hashes
    h = ((c_idx + key1) * mx.array(0x9E3779B1, dtype=u32)) ^ key2
    h = _mix_u32(h)  # (B, S, C)

    order = mx.argsort(h, axis=-1)  # (B, S, C) permutation of 0..C-1
    k_clamped = mx.clip(k_zero.astype(mx.int32), 0, C)
    is_drop_sorted = mx.arange(C, dtype=mx.int32)[None, None, :] < k_clamped[..., None]
    return mx.put_along_axis(
        mx.zeros((B, S, C), dtype=mx.bool_), order, is_drop_sorted, axis=-1
    )


def make_pregate_mag_matched_channel_mask(
    k_zero: mx.array,
    pre_gate_flat: mx.array,
) -> mx.array:
    """
    Generate a boolean drop mask of shape `(B, S, C)` that drops EXACTLY `k_zero[b, s]`
    channels with the SMALLEST `|pre_gate_flat[b, s, c]|` per token.
    """
    B, S, C = (
        int(pre_gate_flat.shape[0]),
        int(pre_gate_flat.shape[1]),
        int(pre_gate_flat.shape[2]),
    )
    if C <= 0:
        return mx.zeros((B, S, 0), dtype=mx.bool_)
    order = mx.argsort(mx.abs(pre_gate_flat).astype(mx.float32), axis=-1)
    k_clamped = mx.clip(k_zero.astype(mx.int32), 0, C)
    is_drop_sorted = mx.arange(C, dtype=mx.int32)[None, None, :] < k_clamped[..., None]
    return mx.put_along_axis(
        mx.zeros((B, S, C), dtype=mx.bool_), order, is_drop_sorted, axis=-1
    )


def _resolve_frac_k(num_channels: int, frac: float) -> int:
    if num_channels <= 0 or frac <= 0.0:
        return 0
    return min(num_channels, max(1, int(round(num_channels * float(frac)))))


def make_top_frac_channel_mask(
    gate_vals_flat: mx.array,
    top_frac: float,
) -> mx.array:
    """
    Generate a boolean drop mask of shape `(B, S, C)` that drops the exact top
    `round(C * top_frac)` widest-open channels (largest `gate_vals_flat`) per token.
    """
    B, S, C = (
        int(gate_vals_flat.shape[0]),
        int(gate_vals_flat.shape[1]),
        int(gate_vals_flat.shape[2]),
    )
    k_top = _resolve_frac_k(C, top_frac)
    if C <= 0 or k_top <= 0:
        return mx.zeros((B, S, C), dtype=mx.bool_)
    order = mx.argsort(-gate_vals_flat.astype(mx.float32), axis=-1)
    is_drop_sorted = mx.broadcast_to(
        mx.arange(C, dtype=mx.int32)[None, None, :] < mx.array(k_top, dtype=mx.int32),
        (B, S, C),
    )
    return mx.put_along_axis(
        mx.zeros((B, S, C), dtype=mx.bool_), order, is_drop_sorted, axis=-1
    )


def make_rand_frac_channel_mask(
    gate_vals_flat: mx.array,
    rand_frac: float,
    *,
    seed: int = DEFAULT_SEED,
    item_idx: int = 0,
    layer_idx: int = 0,
    call_step: int = 0,
    pos_offset: int | mx.array = 0,
) -> mx.array:
    """
    Generate a boolean drop mask of shape `(B, S, C)` that drops the exact same
    per-token channel count `round(C * rand_frac)` as `make_top_frac_channel_mask`,
    chosen uniformly at random via collision-free bijective uint32 hash permutation
    (100% independent of gate values).
    """
    B, S, C = (
        int(gate_vals_flat.shape[0]),
        int(gate_vals_flat.shape[1]),
        int(gate_vals_flat.shape[2]),
    )
    k_val = _resolve_frac_k(C, rand_frac)
    if C <= 0 or k_val <= 0:
        return mx.zeros((B, S, C), dtype=mx.bool_)
    k_zero = mx.full((B, S), k_val, dtype=mx.int32)
    return make_matched_random_channel_mask(
        k_zero=k_zero,
        num_channels=C,
        seed=seed,
        item_idx=item_idx,
        layer_idx=layer_idx,
        call_step=call_step,
        pos_offset=pos_offset,
    )


class _MaskTelemetryTracker:
    """
    Tracks exact channel drop counts & per-token parity without blocking Metal decode.
    Uses `mx.async_eval` on tiny int64 scalars and drains periodically / on demand.
    """

    def __init__(self, *, mode: str):
        self.mode = mode
        self._pending: list[tuple[int, int, mx.array, mx.array, mx.array, mx.array | None]] = []
        self._per_layer: dict[int, dict[str, int]] = {}

    def record(
        self,
        l_idx: int,
        real_drop_flat: mx.array,
        applied_drop_flat: mx.array,
        *,
        aux_drop_flat: mx.array | None = None,
    ) -> None:
        real_per_tok = mx.sum(real_drop_flat.astype(mx.int32), axis=-1)
        app_per_tok = mx.sum(applied_drop_flat.astype(mx.int32), axis=-1)
        n_real = mx.sum(real_per_tok.astype(mx.int64))
        n_app = mx.sum(app_per_tok.astype(mx.int64))
        n_mis = mx.sum((real_per_tok != app_per_tok).astype(mx.int64))
        if aux_drop_flat is not None:
            n_aux = mx.sum(aux_drop_flat.astype(mx.int64))
            mx.async_eval(n_real, n_app, n_mis, n_aux)
        else:
            n_aux = None
            mx.async_eval(n_real, n_app, n_mis)
        self._pending.append((int(l_idx), int(real_drop_flat.size), n_real, n_app, n_mis, n_aux))
        if len(self._pending) >= 64:
            self.flush()

    def flush(self) -> None:
        if not self._pending:
            return
        to_eval = []
        for _, _, nr, na, nm, nx in self._pending:
            to_eval.extend([nr, na, nm])
            if nx is not None:
                to_eval.append(nx)
        mx.eval(*to_eval)
        for l_idx, total_ch, nr, na, nm, nx in self._pending:
            st = self._per_layer.setdefault(
                l_idx,
                {
                    "total_channels": 0,
                    "real_lt_thresh_count": 0,
                    "dropped_count": 0,
                    "per_token_mismatch_count": 0,
                    "aux_lt_thresh_count": 0,
                    "has_aux": 0,
                },
            )
            st["total_channels"] += total_ch
            st["real_lt_thresh_count"] += int(nr.item())
            st["dropped_count"] += int(na.item())
            st["per_token_mismatch_count"] += int(nm.item())
            if nx is not None:
                st["aux_lt_thresh_count"] += int(nx.item())
                st["has_aux"] = 1
        self._pending.clear()

    def reset(self) -> None:
        self._pending.clear()
        self._per_layer.clear()

    def summarize(self, *, aux_label: str = "abs_silu_z_lt_thresh") -> dict[str, Any]:
        self.flush()
        tot_ch = sum(s["total_channels"] for s in self._per_layer.values())
        tot_real = sum(s["real_lt_thresh_count"] for s in self._per_layer.values())
        tot_drop = sum(s["dropped_count"] for s in self._per_layer.values())
        tot_mis = sum(s["per_token_mismatch_count"] for s in self._per_layer.values())
        has_aux = any(s["has_aux"] for s in self._per_layer.values())
        tot_aux = sum(s["aux_lt_thresh_count"] for s in self._per_layer.values())

        denom = max(1, tot_ch)
        overall: dict[str, Any] = {
            "mode": self.mode,
            "total_channels": tot_ch,
            "real_lt_thresh_count": tot_real,
            "dropped_count": tot_drop,
            "dropped_rand_count": tot_drop if "rand" in self.mode else 0,
            "real_lt_thresh_frac": round(tot_real / denom, 6),
            "dropped_frac": round(tot_drop / denom, 6),
            "dropped_rand_frac": round(tot_drop / denom, 6) if "rand" in self.mode else 0.0,
            "per_token_mismatch_count": tot_mis,
        }
        if has_aux:
            overall[f"{aux_label}_count"] = tot_aux
            overall[f"{aux_label}_frac"] = round(tot_aux / denom, 6)

        per_layer_out: dict[str, Any] = {}
        for l_idx in sorted(self._per_layer.keys()):
            s = self._per_layer[l_idx]
            ld = max(1, s["total_channels"])
            entry: dict[str, Any] = {
                "total_channels": s["total_channels"],
                "real_lt_thresh_count": s["real_lt_thresh_count"],
                "dropped_count": s["dropped_count"],
                "real_lt_thresh_frac": round(s["real_lt_thresh_count"] / ld, 6),
                "dropped_frac": round(s["dropped_count"] / ld, 6),
                "per_token_mismatch_count": s["per_token_mismatch_count"],
            }
            if "rand" in self.mode:
                entry["dropped_rand_count"] = s["dropped_count"]
                entry["dropped_rand_frac"] = entry["dropped_frac"]
            if s["has_aux"]:
                entry[f"{aux_label}_count"] = s["aux_lt_thresh_count"]
                entry[f"{aux_label}_frac"] = round(s["aux_lt_thresh_count"] / ld, 6)
            per_layer_out[str(l_idx)] = entry

        return {"overall": overall, "per_layer": per_layer_out}


_BASE_MASK_TEL_COUNT_KEYS: frozenset[str] = frozenset(
    {
        "real_lt_thresh_count",
        "dropped_count",
        "dropped_rand_count",
        "per_token_mismatch_count",
    }
)


def _merge_mask_telemetry_bucket(
    prev_entry: dict[str, Any] | None,
    new_entry: dict[str, Any] | None,
    *,
    mode: str,
    is_overall: bool,
) -> dict[str, Any]:
    a = prev_entry if isinstance(prev_entry, dict) else {}
    b = new_entry if isinstance(new_entry, dict) else {}

    tot_ch = int(a.get("total_channels") or 0) + int(b.get("total_channels") or 0)
    tot_real = int(a.get("real_lt_thresh_count") or 0) + int(b.get("real_lt_thresh_count") or 0)
    tot_drop = int(a.get("dropped_count") or 0) + int(b.get("dropped_count") or 0)
    tot_mis = int(a.get("per_token_mismatch_count") or 0) + int(b.get("per_token_mismatch_count") or 0)
    denom = max(1, tot_ch)
    is_rand = "rand" in mode

    out: dict[str, Any] = {}
    if is_overall:
        out["mode"] = mode
    out["total_channels"] = tot_ch
    out["real_lt_thresh_count"] = tot_real
    out["dropped_count"] = tot_drop
    if is_overall:
        tot_rand = (
            int(a.get("dropped_rand_count") if a.get("dropped_rand_count") is not None else (a.get("dropped_count") or 0))
            + int(b.get("dropped_rand_count") if b.get("dropped_rand_count") is not None else (b.get("dropped_count") or 0))
            if is_rand
            else int(a.get("dropped_rand_count") or 0) + int(b.get("dropped_rand_count") or 0)
        )
        out["dropped_rand_count"] = tot_rand
        out["real_lt_thresh_frac"] = round(tot_real / denom, 6)
        out["dropped_frac"] = round(tot_drop / denom, 6)
        out["dropped_rand_frac"] = round(tot_rand / denom, 6) if (is_rand or tot_rand > 0) else 0.0
        out["per_token_mismatch_count"] = tot_mis
    else:
        out["real_lt_thresh_frac"] = round(tot_real / denom, 6)
        out["dropped_frac"] = round(tot_drop / denom, 6)
        out["per_token_mismatch_count"] = tot_mis
        if is_rand or "dropped_rand_count" in a or "dropped_rand_count" in b:
            tot_rand = int(
                a.get("dropped_rand_count")
                if a.get("dropped_rand_count") is not None
                else ((a.get("dropped_count") or 0) if is_rand else 0)
            ) + int(
                b.get("dropped_rand_count")
                if b.get("dropped_rand_count") is not None
                else ((b.get("dropped_count") or 0) if is_rand else 0)
            )
            out["dropped_rand_count"] = tot_rand
            out["dropped_rand_frac"] = round(tot_rand / denom, 6)

    aux_count_keys = sorted(
        k
        for k in (set(a.keys()) | set(b.keys()))
        if k.endswith("_count") and k not in _BASE_MASK_TEL_COUNT_KEYS
    )
    for ak in aux_count_keys:
        av = int(a.get(ak) or 0) + int(b.get(ak) or 0)
        out[ak] = av
        frac_key = ak[: -len("_count")] + "_frac"
        out[frac_key] = round(av / denom, 6)

    return out


def _merge_mask_telemetry(
    prev_tel: dict[str, Any] | None,
    new_tel: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Merge two `get_mask_telemetry()` dictionaries (e.g. immutable pre-run snapshot +
    incremental resume telemetry) without mutating either input. Sums both base counters
    and dynamic `*_lt_thresh_count` aux keys and recomputes all `*_frac` fields cleanly.
    """
    p = prev_tel if isinstance(prev_tel, dict) else {}
    n = new_tel if isinstance(new_tel, dict) else {}
    if not p and not n:
        return {}
    if not p:
        return copy.deepcopy(n)
    if not n:
        return copy.deepcopy(p)

    merged: dict[str, Any] = {}
    all_subsystems = list(dict.fromkeys([*p.keys(), *n.keys()]))
    for sub_k in all_subsystems:
        ps = p.get(sub_k)
        ns = n.get(sub_k)
        if not isinstance(ps, dict) or not ps:
            merged[sub_k] = copy.deepcopy(ns) if isinstance(ns, dict) else {}
            continue
        if not isinstance(ns, dict) or not ns:
            merged[sub_k] = copy.deepcopy(ps)
            continue

        p_ov = ps.get("overall") if isinstance(ps.get("overall"), dict) else {}
        n_ov = ns.get("overall") if isinstance(ns.get("overall"), dict) else {}
        p_mode = str(p_ov.get("mode") or "")
        n_mode = str(n_ov.get("mode") or "")
        if p_mode and n_mode and p_mode != n_mode:
            raise ValueError(
                f"Cannot merge mask telemetry for {sub_k!r} with mismatched modes: "
                f"{p_mode!r} != {n_mode!r}"
            )
        mode = n_mode or p_mode

        merged_ov = _merge_mask_telemetry_bucket(p_ov, n_ov, mode=mode, is_overall=True)

        p_pl_raw = ps.get("per_layer") if isinstance(ps.get("per_layer"), dict) else {}
        n_pl_raw = ns.get("per_layer") if isinstance(ns.get("per_layer"), dict) else {}
        p_pl = {str(k): v for k, v in p_pl_raw.items()}
        n_pl = {str(k): v for k, v in n_pl_raw.items()}
        layer_keys = sorted(
            set(p_pl.keys()) | set(n_pl.keys()),
            key=lambda k: (0, int(k)) if k.isdigit() else (1, k),
        )
        merged_pl: dict[str, Any] = {}
        for lk in layer_keys:
            merged_pl[lk] = _merge_mask_telemetry_bucket(
                p_pl.get(lk), n_pl.get(lk), mode=mode, is_overall=False
            )

        merged[sub_k] = {"overall": merged_ov, "per_layer": merged_pl}

    return merged


# ---------------------------------------------------------------------------
# 3. PLE Mean-Vector Builders (Empirical & Data-Free Zero-Leakage)
# ---------------------------------------------------------------------------
def _find_ple_module(model: nn.Module) -> tuple[int, nn.Module]:
    bb = getattr(model, "model", model)
    for idx, layer in enumerate(bb.layers):
        ple = getattr(layer, "ple", None)
        if ple is not None:
            return idx, ple
    raise RuntimeError("No layer with `.ple` found on model")


def vector_cosine(v1: mx.array, v2: mx.array) -> float:
    """Cosine similarity between two vectors (flattened in float64)."""
    a = np.array(v1.astype(mx.float32), dtype=np.float64).ravel()
    b = np.array(v2.astype(mx.float32), dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def compute_empirical_ple_mean(
    model: nn.Module,
    eng0_chunk: Sequence[int],
    *,
    ple_cache: PrefillPLECache | None = None,
) -> dict[str, Any]:
    """
    Compute the exact 4 KB empirical mean PLE vector `(1, 1, embed_dim)` in bf16
    over English chunk 0 (using `ple_cache` if populated, else live `ple_embedding`).
    """
    _, ple_mod = _find_ple_module(model)
    orig_emb = ple_mod.ple_embedding
    eos_id = int(orig_emb.eos_token_id)
    ngram_size = int(orig_emb.ngram_size)

    ids_eng0 = mx.array([list(eng0_chunk)], dtype=mx.int32)
    real_emb = None
    if ple_cache is not None:
        key = np.ascontiguousarray(np.array(ids_eng0, dtype=np.int32)).tobytes()
        cached = ple_cache._cache.get(key)
        if cached is not None:
            real_emb = mx.array(cached).view(mx.bfloat16)
    if real_emb is None:
        real_emb = orig_emb(ids_eng0, cache=None)
        mx.eval(real_emb)

    emb_f32 = real_emb.astype(mx.float32)
    emp_emb_rms = float(mx.sqrt(mx.mean(emb_f32 * emb_f32)).item())
    mean_vec = mx.mean(emb_f32, axis=(0, 1), keepdims=True).astype(mx.bfloat16)
    mx.eval(mean_vec)
    mean_vec_rms = float(mx.sqrt(mx.mean(mean_vec.astype(mx.float32) ** 2)).item())
    embed_dim = int(real_emb.shape[-1])
    del ids_eng0, real_emb, emb_f32
    mx.clear_cache()

    return {
        "mean_vec": mean_vec,
        "mean_vec_rms": mean_vec_rms,
        "emp_emb_rms": emp_emb_rms,
        "embed_dim": embed_dim,
        "eos_token_id": eos_id,
        "ngram_size": ngram_size,
        "table_bytes": int(mean_vec.nbytes),
    }


def compute_data_free_ple_table_mean(
    model: nn.Module,
    *,
    n_samples_per_head: int = 4096,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """
    Compute a strictly DATA-FREE 4 KB mean PLE vector by uniformly sampling rows
    directly from `ple_embedding`'s n-gram tables (zero text corpus, zero leakage!).
    Supports both `MmapNGramEmbedding` (`_tables`) and in-memory `NGramEmbedding`
    (`ngram_embedding`).
    """
    _, ple_mod = _find_ple_module(model)
    orig_emb = ple_mod.ple_embedding
    eos_id = int(orig_emb.eos_token_id)
    ngram_size = int(orig_emb.ngram_size)

    head_means: list[mx.array] = []
    rows_sampled_total = 0

    if hasattr(orig_emb, "_tables") and getattr(orig_emb, "_tables", None):
        # MmapNGramEmbedding path (zero Metal weight residency, chunked dequantize)
        for h, (w_view, s_view, b_view) in enumerate(orig_emb._tables):
            n_rows = int(w_view.shape[0])
            if n_rows <= n_samples_per_head:
                rows = np.arange(n_rows, dtype=np.int64)
            else:
                rng = np.random.default_rng(int(seed) + 1009 * h)
                rows = rng.integers(0, n_rows, size=int(n_samples_per_head), dtype=np.int64)
            rows_sampled_total += int(rows.size)

            acc_sum = None
            chunk_sz = 1024
            for i0 in range(0, rows.size, chunk_sz):
                r = rows[i0 : i0 + chunk_sz]
                w_mx = mx.array(np.ascontiguousarray(w_view[r]))
                s_mx = mx.array(np.ascontiguousarray(s_view[r])).view(mx.bfloat16)
                b_mx = mx.array(np.ascontiguousarray(b_view[r])).view(mx.bfloat16)
                deq = mx.dequantize(
                    w_mx,
                    scales=s_mx,
                    biases=b_mx,
                    group_size=orig_emb.group_size,
                    bits=orig_emb.bits,
                    mode=orig_emb.mode,
                ).astype(mx.float32)
                s_blk = mx.sum(deq, axis=0)
                mx.eval(s_blk)
                acc_sum = s_blk if acc_sum is None else (acc_sum + s_blk)
                del w_mx, s_mx, b_mx, deq
            assert acc_sum is not None
            h_mean = acc_sum / float(rows.size)
            mx.eval(h_mean)
            head_means.append(h_mean)
            mx.clear_cache()
    elif hasattr(orig_emb, "ngram_embedding"):
        # Standard in-memory NGramEmbedding path (e.g. CPU unit tests)
        for h, table in enumerate(orig_emb.ngram_embedding):
            n_rows = int(table.weight.shape[0])
            if n_rows <= n_samples_per_head:
                rows = np.arange(n_rows, dtype=np.int32)
            else:
                rng = np.random.default_rng(int(seed) + 1009 * h)
                rows = rng.integers(0, n_rows, size=int(n_samples_per_head), dtype=np.int32)
            rows_sampled_total += int(rows.size)
            vals = table(mx.array(rows, dtype=mx.int32)).astype(mx.float32)
            h_mean = mx.mean(vals, axis=0)
            mx.eval(h_mean)
            head_means.append(h_mean)
    else:
        raise RuntimeError(
            f"Unsupported ple_embedding type for data-free table mean: {type(orig_emb).__name__}"
        )

    mean_vec = mx.concatenate(head_means, axis=-1).reshape(1, 1, -1).astype(mx.bfloat16)
    mx.eval(mean_vec)
    mean_vec_rms = float(mx.sqrt(mx.mean(mean_vec.astype(mx.float32) ** 2)).item())
    embed_dim = int(mean_vec.shape[-1])
    mx.clear_cache()

    return {
        "mean_vec": mean_vec,
        "mean_vec_rms": mean_vec_rms,
        "embed_dim": embed_dim,
        "eos_token_id": eos_id,
        "ngram_size": ngram_size,
        "table_bytes": int(mean_vec.nbytes),
        "n_samples_per_head": int(n_samples_per_head),
        "rows_sampled_total": int(rows_sampled_total),
        "seed": int(seed),
    }


# ---------------------------------------------------------------------------
# 4. Extended Reversible Qwen4 Hook Registry (`P3HookContext`)
# ---------------------------------------------------------------------------
_P3_INTERCEPT_KEYS: frozenset[str] = frozenset(
    {
        "qsa_gate_threshold",
        "qsa_rand_matched_thresh",
        "qsa_pregate_mag_matched_thresh",
        "qsa_drop_top_frac",
        "qsa_drop_rand_frac",
        "deltanet_z_threshold",
        "deltanet_rand_matched_thresh",
        "deltanet_pregate_mag_matched_thresh",
    }
)


def _refine_bf16_vec_rms(vec_bf16: mx.array, target_rms: float) -> mx.array:
    """
    Deterministically refine a bf16 vector so its float32 RMS matches `target_rms`
    within `<= 1e-5` (even on small `embed_dim` like 64) via bf16 rescaling +
    minimal 1-ULP coordinate nudges in sign-magnitude bf16 `uint16` space.
    """
    target = float(target_rms)
    orig_shape = vec_bf16.shape
    v_bf = vec_bf16.astype(mx.bfloat16).reshape(-1)
    mx.eval(v_bf)
    n = int(v_bf.size)
    if n == 0 or target <= 0.0:
        return v_bf.reshape(orig_shape)

    def _u16_to_f32_np(u16: np.ndarray) -> np.ndarray:
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

    def _f32_to_bf16_u16(arr_f32: np.ndarray) -> np.ndarray:
        mx_bf = mx.array(arr_f32.astype(np.float32), dtype=mx.bfloat16)
        mx.eval(mx_bf)
        return np.array(mx_bf.view(mx.uint16), dtype=np.uint16)

    u16 = np.array(v_bf.view(mx.uint16), dtype=np.uint16)
    f32 = _u16_to_f32_np(u16).astype(np.float64)
    cur_rms = math.sqrt(float(np.mean(f32 * f32)))

    # Step 1: fast multiplicative rescaling in bf16
    for _ in range(4):
        if abs(cur_rms - target) <= 1e-5 or cur_rms <= 1e-12:
            break
        cand_u16 = _f32_to_bf16_u16((f32 * (target / cur_rms)).astype(np.float32))
        cand_f64 = _u16_to_f32_np(cand_u16).astype(np.float64)
        cand_rms = math.sqrt(float(np.mean(cand_f64 * cand_f64)))
        if abs(cand_rms - target) < abs(cur_rms - target):
            u16, f32, cur_rms = cand_u16, cand_f64, cand_rms
        else:
            break

    # Step 2: minimal greedy 1-ULP sign-magnitude nudges if bf16 quantization drift > 1e-5
    target_ss = float(n) * (target * target)
    cur_ss = float(np.sum(f32 * f32))
    max_steps = min(n, 64)
    for _ in range(max_steps):
        cur_rms = math.sqrt(max(cur_ss, 0.0) / n)
        if abs(cur_rms - target) <= 1e-5:
            break
        need_up = cur_ss < target_ss
        mags = u16 & np.uint16(0x7FFF)
        if need_up:
            valid = mags < np.uint16(0x7F7F)
            cand_u = np.where(valid, u16 + np.uint16(1), u16)
        else:
            valid = mags > np.uint16(0)
            cand_u = np.where(valid, u16 - np.uint16(1), u16)
        if not np.any(valid):
            break
        cand_vals = _u16_to_f32_np(cand_u).astype(np.float64)
        deltas_ss = (cand_vals * cand_vals) - (f32 * f32)
        new_errs = np.where(valid, np.abs((cur_ss + deltas_ss) - target_ss), np.inf)
        best_i = int(np.argmin(new_errs))
        if float(new_errs[best_i]) >= abs(cur_ss - target_ss) - 1e-15:
            break
        u16[best_i] = cand_u[best_i]
        cur_ss += float(deltas_ss[best_i])
        f32[best_i] = cand_vals[best_i]

    out = mx.array(u16, dtype=mx.uint16).view(mx.bfloat16).reshape(orig_shape)
    mx.eval(out)
    return out


class P3HookContext(ModelHookContext):
    """
    Reversible Qwen4-35B-A3B intervention & telemetry context extending `ModelHookContext`
    without modifying `src/qwen4_pass2_common.py`.

    Adds:
      - Exact per-token matched-sparsity random & pre-gate magnitude channel masks
        for QSA and DeltaNet + top-frac widest-open gate drop (L31 sniper proof).
      - 4 KB PLE replacements (`ple_4kb_mean`, `ple_4kb_table_mean`,
        `ple_4kb_rand_norm_matched`) + `ple_mode="ple_gate_respecting_norm"`.
      - `pos=0/1` boundary PLE ablations (`ple_pos01_zero`, `ple_pos01_cap_gate`)
        with exact sequence offset tracking across prefill & decode.
      - `L0..39` 4-stream spike telemetry (`capture_stream_spikes=True`).
      - Passive full-stack gate census + ShortGPT Block Influence + `attn_delta_ratio`
        (`passive_gate_census=True`).
    """

    def __init__(self, model: nn.Module, config_dict: dict[str, Any] | None = None):
        super().__init__(model, config_dict)
        self._saved_ple_mod: nn.Module | None = None
        self._saved_ple_emb: nn.Module | None = None
        self.active_ple_table_bytes: int | None = None
        self.active_ple_actual_rms: float | None = None

        # Per-item deterministic counters
        self._item_idx: int = 0
        self._qsa_call_step: dict[int, int] = {}
        self._qsa_pos_counter: dict[int, int] = {}
        self._dn_call_step: dict[int, int] = {}
        self._dn_pos_counter: dict[int, int] = {}
        self._ple_pos_counter: int = 0
        self._ple_cache_pos: dict[int, int] = {}
        self._current_abs_pos_offset: int | None = None

        # Mask parity telemetry trackers
        self._qsa_mask_tracker: _MaskTelemetryTracker | None = None
        self._dn_mask_tracker: _MaskTelemetryTracker | None = None

        # Boundary pos=0/1 telemetry
        self.pos01_telemetry: dict[str, Any] = {
            "ablated_positions": 0,
            "untouched_positions": 0,
            "pos01_gate_before_vals": [],
            "pos01_gate_after_vals": [],
        }

        # Spike telemetry
        self._spike_domain: str = "default"
        self._spike_chunk_idx: int = 0
        self._spike_per_domain: dict[str, dict[str, Any]] = {}
        self._spike_target_probes: dict[str, dict[int, dict[str, Any]]] = {
            "math_c0_pos1_s2": {},
            "python_c0_pos0_s0": {},
        }

        # Passive gate census + ShortGPT BI + attn_delta_ratio
        self._census_layers: dict[int, dict[str, Any]] = {}

    def _chain_module_hook(self, mod: nn.Module, hook_fn: Callable[..., Any]) -> None:
        """Register `hook_fn` on `mod`, composing cleanly if a hook is already attached."""
        prev_hook = getattr(mod, "_pass2_hook", None)
        if prev_hook is None:
            self._register_module_hook(mod, hook_fn)
            return

        def _composed(self_mod, orig_call, *args, _prev=prev_hook, _cur=hook_fn, **kwargs):
            def _call_prev(sm, *a, **kw):
                return _prev(sm, orig_call, *a, **kw)

            return _cur(self_mod, _call_prev, *args, **kwargs)

        mod._pass2_hook = _composed

    def set_spike_context(self, domain: str, chunk_idx: int) -> None:
        """Label the active `(domain, chunk_idx)` for `capture_stream_spikes` telemetry."""
        self._spike_domain = str(domain)
        self._spike_chunk_idx = int(chunk_idx)

    def reset_state(self, *, item_idx: int = 0) -> None:
        """Reset all per-prompt / per-chunk transient counters without erasing aggregated telemetry."""
        if self._qsa_mask_tracker is not None:
            self._qsa_mask_tracker.flush()
        if self._dn_mask_tracker is not None:
            self._dn_mask_tracker.flush()
        super().reset_state()
        self._item_idx = int(item_idx)
        for k in list(self._qsa_call_step.keys()):
            self._qsa_call_step[k] = 0
            self._qsa_pos_counter[k] = 0
        for k in list(self._dn_call_step.keys()):
            self._dn_call_step[k] = 0
            self._dn_pos_counter[k] = 0
        self._ple_pos_counter = 0
        self._ple_cache_pos.clear()
        self._current_abs_pos_offset = None

    def reset_telemetry(self) -> None:
        """Clear aggregated telemetry counters (mask parity, PLE, spikes, passive census)."""
        self.ple_telemetry.clear()
        if self._qsa_mask_tracker is not None:
            self._qsa_mask_tracker.reset()
        if self._dn_mask_tracker is not None:
            self._dn_mask_tracker.reset()
        self.pos01_telemetry = {
            "ablated_positions": 0,
            "untouched_positions": 0,
            "pos01_gate_before_vals": [],
            "pos01_gate_after_vals": [],
        }
        self._spike_per_domain.clear()
        self._spike_target_probes = {"math_c0_pos1_s2": {}, "python_c0_pos0_s0": {}}
        for rec in self._census_layers.values():
            rec["gate_acc"] = _GateDistributionAccumulator(hist_max=1.0)
            rec["bi_sum"] = 0.0
            rec["bi_count"] = 0
            rec["delta_ratio_sum"] = 0.0
            rec["delta_ratio_count"] = 0

    def restore(self) -> None:
        """Unwind all P3 and parent hooks, restoring PLE embedding and every patched class."""
        try:
            if self._qsa_mask_tracker is not None:
                try:
                    self._qsa_mask_tracker.flush()
                except Exception:
                    pass
            if self._dn_mask_tracker is not None:
                try:
                    self._dn_mask_tracker.flush()
                except Exception:
                    pass
            if self._saved_ple_mod is not None and self._saved_ple_emb is not None:
                self._saved_ple_mod.ple_embedding = self._saved_ple_emb
                self._saved_ple_mod = None
                self._saved_ple_emb = None
        finally:
            super().restore()

    def _install_all(self) -> None:
        cfg = self.config
        ple_pos01_mode = cfg.get("ple_pos01_mode")
        ple_zt_mode = cfg.get("ple_zero_table_mode")
        ple_rep = cfg.get("ple_replacement_emb")
        ple_mode = cfg.get("ple_mode")
        ple_capture = bool(cfg.get("ple_capture", False))
        p3_handles_ple = bool(
            ple_pos01_mode is not None
            or ple_zt_mode is not None
            or ple_rep is not None
            or ple_mode == "ple_gate_respecting_norm"
            or ple_capture
        )

        # Let parent ModelHookContext install all non-P3 hooks cleanly (no duplicate overwrites)
        parent_cfg = {k: v for k, v in cfg.items() if k not in _P3_INTERCEPT_KEYS}
        if p3_handles_ple:
            parent_cfg.pop("ple_mode", None)
            parent_cfg.pop("ple_capture", None)
            parent_cfg.pop("ple_telemetry_cb", None)

        orig_cfg = self.config
        self.config = parent_cfg
        try:
            super()._install_all()
        finally:
            self.config = orig_cfg

        # Install P3-specific extensions
        if p3_handles_ple:
            self._install_p3_ple_hooks()
        self._install_p3_channel_mask_hooks()
        if bool(cfg.get("capture_stream_spikes", False)):
            self._install_stream_spike_hooks()
        if bool(cfg.get("passive_gate_census", False)):
            self._install_passive_gate_census_hooks()

    # ------------------------------------------------------------------
    # P3 Extension A: PLE Zero-Table, Algebraic-Theorem & pos=0/1 Hooks
    # ------------------------------------------------------------------
    def _install_p3_ple_hooks(self) -> None:
        cfg = self.config
        bb = self._backbone()
        _, ple_mod = _find_ple_module(self.model)

        # 1. Optional 4 KB ZeroTablePLEEmbedding replacement
        ple_zt_mode = cfg.get("ple_zero_table_mode")
        ple_rep = cfg.get("ple_replacement_emb")
        if ple_rep is not None or ple_zt_mode is not None:
            orig_emb = ple_mod.ple_embedding
            self._saved_ple_mod = ple_mod
            self._saved_ple_emb = orig_emb
            if ple_rep is not None:
                new_emb = ple_rep
            else:
                mode_norm = str(ple_zt_mode)
                eos_id = int(orig_emb.eos_token_id)
                ngram_size = int(orig_emb.ngram_size)
                seed = int(cfg.get("ple_seed", cfg.get("seed", DEFAULT_SEED)))
                mean_vec = cfg.get("ple_mean_vec")
                target_rms = cfg.get("ple_target_rms")

                if mode_norm in ("ple_4kb_mean", "ple_4kb_table_mean", "mean", "table_mean"):
                    if mean_vec is None:
                        raise ValueError(f"ple_mean_vec is required for ple_zero_table_mode={mode_norm!r}")
                    embed_dim = int(mean_vec.size)
                    mv_bf16 = mean_vec.reshape(1, 1, embed_dim).astype(mx.bfloat16)
                    mx.eval(mv_bf16)
                    actual_rms = float(mx.sqrt(mx.mean(mv_bf16.astype(mx.float32) ** 2)).item())
                    new_emb = ZeroTablePLEEmbedding(
                        mode="mean",
                        embed_dim=embed_dim,
                        target_rms=actual_rms,
                        seed=seed,
                        eos_token_id=eos_id,
                        ngram_size=ngram_size,
                        mean_vec=mv_bf16,
                    )
                elif mode_norm in ("ple_4kb_rand_norm_matched", "rand_norm_matched", "const"):
                    if target_rms is None:
                        if mean_vec is not None:
                            mv_bf16 = mean_vec.astype(mx.bfloat16)
                            mx.eval(mv_bf16)
                            target_rms = float(mx.sqrt(mx.mean(mv_bf16.astype(mx.float32) ** 2)).item())
                        else:
                            raise ValueError(
                                "ple_target_rms (or ple_mean_vec) is required for ple_4kb_rand_norm_matched"
                            )
                    if "ple_embed_dim" in cfg:
                        embed_dim = int(cfg["ple_embed_dim"])
                    elif mean_vec is not None:
                        embed_dim = int(mean_vec.size)
                    elif hasattr(ple_mod, "key_proj") and hasattr(ple_mod.key_proj, "weight"):
                        kp = ple_mod.key_proj
                        if hasattr(kp, "scales"):
                            embed_dim = int(kp.scales.shape[1] * kp.group_size)
                        else:
                            embed_dim = int(kp.weight.shape[1])
                    else:
                        embed_dim = int(ple_mod.d)
                    new_emb = ZeroTablePLEEmbedding(
                        mode="const",
                        embed_dim=embed_dim,
                        target_rms=float(target_rms),
                        seed=seed,
                        eos_token_id=eos_id,
                        ngram_size=ngram_size,
                    )
                    if new_emb.const_vec is not None:
                        new_emb.const_vec = _refine_bf16_vec_rms(
                            new_emb.const_vec, float(target_rms)
                        )
                else:
                    raise ValueError(f"Unsupported ple_zero_table_mode: {ple_zt_mode!r}")

            ple_mod.ple_embedding = new_emb
            self.active_ple_table_bytes = getattr(new_emb, "table_bytes", None)
            if getattr(new_emb, "const_vec", None) is not None:
                cv = new_emb.const_vec
                self.active_ple_actual_rms = float(mx.sqrt(mx.mean(cv.astype(mx.float32) ** 2)).item())

        ple_mode = str(cfg.get("ple_mode") or "baseline")
        ple_pos01_mode = cfg.get("ple_pos01_mode")
        ple_pos01_gate_cap = float(cfg.get("ple_pos01_gate_cap", 0.05))
        ple_capture = bool(cfg.get("ple_capture", False))
        ple_cb = cfg.get("ple_telemetry_cb")

        need_ple_call_hook = (
            ple_mode != "baseline"
            or ple_pos01_mode is not None
            or ple_capture
            or ple_cb is not None
        )
        if not need_ple_call_hook:
            return

        if ple_pos01_mode is not None:
            if ple_pos01_mode not in ("ple_pos01_zero", "ple_pos01_cap_gate"):
                raise ValueError(f"Unsupported ple_pos01_mode: {ple_pos01_mode!r}")
            # Hook backbone __call__ to capture exact global kv_cache offset before layers run
            ctx = self

            def _bb_offset_hook(self_bb, orig_call, ids, cache=None, input_embeddings=None):
                prev_off = ctx._current_abs_pos_offset
                try:
                    if cache is None:
                        ctx._current_abs_pos_offset = 0
                    else:
                        fa = getattr(self_bb, "first_attention", None)
                        ac = cache[fa] if (fa is not None and fa < len(cache)) else None
                        kv = ac[0] if (ac is not None and hasattr(ac, "__getitem__")) else ac
                        if kv is not None and hasattr(kv, "offset"):
                            off = kv.offset
                            ctx._current_abs_pos_offset = (
                                int(off.item()) if isinstance(off, mx.array) and off.size == 1 else int(off)
                            )
                        else:
                            ctx._current_abs_pos_offset = None
                    return orig_call(self_bb, ids, cache, input_embeddings)
                finally:
                    ctx._current_abs_pos_offset = prev_off

            self._chain_module_hook(bb, _bb_offset_hook)

        vocab_size = self._vocab_size()
        ctx = self

        def _p3_ple_hook(
            ple,
            _orig_call,
            hidden: mx.array,
            ids: mx.array,
            cache: Any | None = None,
            *,
            mask: mx.array | None = None,
        ):
            S = int(ids.shape[1])

            # Determine exact absolute start_pos for pos=0/1 tracking
            if ctx._current_abs_pos_offset is not None:
                start_pos = int(ctx._current_abs_pos_offset)
                if cache is not None and not hasattr(cache, "offset"):
                    ctx._ple_cache_pos[id(cache)] = start_pos + S
                    ctx._ple_pos_counter = start_pos + S
            elif cache is None:
                start_pos = 0
            elif hasattr(cache, "offset"):
                off = cache.offset
                start_pos = int(off.item()) if isinstance(off, mx.array) and off.size == 1 else int(off)
            else:
                if cache[2] is None and cache[3] is None:
                    start_pos = 0
                else:
                    start_pos = int(ctx._ple_cache_pos.get(id(cache), ctx._ple_pos_counter))
                ctx._ple_cache_pos[id(cache)] = start_pos + S
                ctx._ple_pos_counter = start_pos + S

            if ple_mode == "no_ple":
                ple_out = mx.zeros_like(hidden)
                if ple_capture or ple_cb is not None:
                    zeros = mx.zeros_like(hidden)
                    stats = compute_post_ple_stream_metrics(
                        hidden, zeros, zeros, ple_out, hidden, hc=ple.hc, d=ple.d
                    )
                    stats["ple_mode"] = ple_mode
                    stats["gate_sig_mean"] = 0.0
                    stats["gate_sig_mean_per_stream"] = [0.0] * int(ple.hc)
                    ctx.ple_telemetry.append(stats)
                    if ple_cb is not None:
                        ple_cb(stats)
                return ple_out

            if mask is not None:
                ids_eff = mx.where(mask, ids, ple.ple_embedding.eos_token_id)
            else:
                ids_eff = ids

            # Always advance cache[3] on real ids_eff FIRST
            emb = ple.ple_embedding(ids_eff, cache)

            if ple_mode == "shuffled_ngram_emb":
                if S > 1:
                    if S not in ctx._derangement_cache:
                        ctx._derangement_cache[S] = mx.array(
                            make_deterministic_derangement(S, seed=42), dtype=mx.int32
                        )
                    emb = emb[:, ctx._derangement_cache[S], :]
                else:
                    fake_ids = (ids_eff + 1337) % vocab_size
                    emb = ple.ple_embedding(fake_ids, cache=None)
            elif ple_mode == "bigram_only":
                mid = emb.shape[-1] // 2
                emb = mx.concatenate([emb[..., :mid], mx.zeros_like(emb[..., mid:])], axis=-1)
            elif ple_mode == "trigram_only":
                mid = emb.shape[-1] // 2
                emb = mx.concatenate([mx.zeros_like(emb[..., :mid]), emb[..., mid:]], axis=-1)

            key = ple.norm_key(ple.key_proj(emb))
            key = key.reshape(*key.shape[:-1], ple.hc, ple.d)
            value = ple.value_proj(emb)
            query = ple.norm_query(hidden)
            query = query.reshape(*query.shape[:-1], ple.hc, ple.d)

            gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(ple.d)
            gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
            gate_sig = mx.sigmoid(gate)  # (B, S, hc, 1)

            is_pos01 = None
            n_pos01 = 0
            if ple_pos01_mode is not None:
                pos_ids = start_pos + mx.arange(S, dtype=mx.int32)
                is_pos01 = (pos_ids == 0) | (pos_ids == 1)  # (S,)
                n_pos01 = sum(1 for p in range(start_pos, start_pos + S) if p in (0, 1))
                ctx.pos01_telemetry["ablated_positions"] += n_pos01
                ctx.pos01_telemetry["untouched_positions"] += S - n_pos01

            if ple_pos01_mode == "ple_pos01_cap_gate" and is_pos01 is not None and n_pos01 > 0:
                g_before = mx.mean(
                    mx.where(is_pos01[None, :, None, None], gate_sig.astype(mx.float32), 0.0)
                )
                cap_arr = mx.array(ple_pos01_gate_cap, dtype=gate_sig.dtype)
                gate_sig = mx.where(
                    is_pos01[None, :, None, None],
                    mx.minimum(gate_sig, cap_arr),
                    gate_sig,
                )
                g_after = mx.mean(
                    mx.where(is_pos01[None, :, None, None], gate_sig.astype(mx.float32), 0.0)
                )
                mx.eval(g_before, g_after)
                scale = float(S) / max(1, n_pos01)
                ctx.pos01_telemetry["pos01_gate_before_vals"].append(float(g_before.item()) * scale)
                ctx.pos01_telemetry["pos01_gate_after_vals"].append(float(g_after.item()) * scale)

            gated_streams = gate_sig * value[..., None, :]  # (B, S, hc, d)
            gated = gated_streams.reshape(*gated_streams.shape[:-2], -1)
            if mask is not None:
                gated = mx.where(mask[..., None], gated, 0)

            if ple_mode == "gated_only_no_conv":
                short_conv = mx.zeros_like(gated)
                ple_out = gated
            elif ple_mode == "no_norm_conv_rescaling":
                short_conv = ple._short_conv(gated, cache)
                ple_out = gated + short_conv
            elif ple_mode == "conv_only_no_gated_skip":
                short_conv = ple._short_conv(ple.norm_conv(gated), cache)
                ple_out = short_conv
            elif ple_mode == "ple_gate_respecting_norm":
                # Algebraic-theorem control: scale AFTER norm_conv so norm_conv cannot cancel gate_sig!
                val_tiled = mx.broadcast_to(
                    value[..., None, :], (*value.shape[:-1], ple.hc, ple.d)
                ).reshape(*value.shape[:-1], -1)
                normed_val = ple.norm_conv(val_tiled).reshape(*value.shape[:-1], ple.hc, ple.d)
                conv_in = (gate_sig * normed_val).reshape(*value.shape[:-1], -1)
                if mask is not None:
                    conv_in = mx.where(mask[..., None], conv_in, 0)
                short_conv = ple._short_conv(conv_in, cache)
                ple_out = gated + short_conv
            else:
                short_conv = ple._short_conv(ple.norm_conv(gated), cache)
                ple_out = gated + short_conv

            if ple_pos01_mode == "ple_pos01_zero" and is_pos01 is not None and n_pos01 > 0:
                g_before = mx.mean(
                    mx.where(is_pos01[None, :, None, None], gate_sig.astype(mx.float32), 0.0)
                )
                mx.eval(g_before)
                scale = float(S) / max(1, n_pos01)
                ctx.pos01_telemetry["pos01_gate_before_vals"].append(float(g_before.item()) * scale)
                ctx.pos01_telemetry["pos01_gate_after_vals"].append(0.0)
                ple_out = mx.where(is_pos01[None, :, None], mx.zeros_like(ple_out), ple_out)

            if ple_capture or ple_cb is not None:
                h_post = hidden + ple_out
                stats = compute_post_ple_stream_metrics(
                    h_post, gated, short_conv, ple_out, hidden, hc=ple.hc, d=ple.d
                )
                gs_f32 = gate_sig[0, :, :, 0].astype(mx.float32)  # (S, hc)
                gs_mean_all = mx.mean(gs_f32)
                gs_mean_stream = mx.mean(gs_f32, axis=0)
                mx.eval(gs_mean_all, gs_mean_stream)
                stats["ple_mode"] = ple_pos01_mode or cfg.get("ple_zero_table_mode") or ple_mode
                stats["gate_sig_mean"] = round(float(gs_mean_all.item()), 6)
                stats["gate_sig_mean_per_stream"] = [
                    round(float(v), 6) for v in gs_mean_stream.tolist()
                ]
                ctx.ple_telemetry.append(stats)
                if ple_cb is not None:
                    ple_cb(stats)

            return ple_out

        self._chain_module_hook(ple_mod, _p3_ple_hook)

    def summarize_ple_telemetry(self) -> dict[str, Any]:
        """Average captured post-PLE telemetry (including gate_sig_mean & per-stream)."""
        if not self.ple_telemetry:
            return {}
        scalar_keys = (
            "cos_offdiag",
            "eff_rank_sval",
            "gated_norm",
            "conv_norm",
            "cos_gated_conv",
            "ratio_total",
            "gate_sig_mean",
        )
        out: dict[str, Any] = {}
        for k in scalar_keys:
            vals = [t[k] for t in self.ple_telemetry if k in t]
            if vals:
                out[k] = round(float(np.mean(vals)), 6)
        ps_vals = [t["gate_sig_mean_per_stream"] for t in self.ple_telemetry if "gate_sig_mean_per_stream" in t]
        if ps_vals:
            out["gate_sig_mean_per_stream"] = [
                round(float(v), 6) for v in np.mean(np.asarray(ps_vals, dtype=np.float64), axis=0)
            ]
        return out

    def summarize_pos01_telemetry(self) -> dict[str, Any]:
        t = self.pos01_telemetry
        b_vals = t["pos01_gate_before_vals"]
        a_vals = t["pos01_gate_after_vals"]
        return {
            "ablated_positions": int(t["ablated_positions"]),
            "untouched_positions": int(t["untouched_positions"]),
            "pos01_gate_before_mean": round(float(np.mean(b_vals)), 6) if b_vals else None,
            "pos01_gate_after_mean": round(float(np.mean(a_vals)), 6) if a_vals else None,
        }

    # ------------------------------------------------------------------
    # P3 Extension B: Channel Denoising, Matched-Random, Pre-Gate Mag & Top-Frac
    # ------------------------------------------------------------------
    def _install_p3_channel_mask_hooks(self) -> None:
        cfg = self.config
        layers = self._layers()
        skip_qsa = set(cfg.get("skip_qsa_layers") or ())
        skip_dn = set(cfg.get("skip_deltanet_layers") or ())
        seed = int(cfg.get("seed", DEFAULT_SEED))
        record_tel = bool(cfg.get("record_mask_telemetry", True))

        # QSA channel mask mode
        qsa_modes = [
            ("threshold", cfg.get("qsa_gate_threshold")),
            ("rand_matched", cfg.get("qsa_rand_matched_thresh")),
            ("pregate_mag_matched", cfg.get("qsa_pregate_mag_matched_thresh")),
            ("drop_top_frac", cfg.get("qsa_drop_top_frac")),
            ("drop_rand_frac", cfg.get("qsa_drop_rand_frac")),
        ]
        active_qsa = [(m, v) for m, v in qsa_modes if v is not None]
        if len(active_qsa) > 1:
            raise ValueError(f"Only one QSA channel mask mode may be active at once, got {active_qsa}")

        if active_qsa:
            q_mode, q_val = active_qsa[0]
            q_val_f = float(q_val)
            all_qsa = [i for i, l in enumerate(layers) if getattr(l, "layer_type", None) == "full_attention"]
            target_qsa = set(cfg.get("qsa_gate_layers") if cfg.get("qsa_gate_layers") is not None else all_qsa)
            self._qsa_mask_tracker = _MaskTelemetryTracker(mode=f"qsa_{q_mode}")
            for l_idx in sorted(target_qsa):
                if l_idx in skip_qsa or l_idx >= len(layers):
                    continue
                layer = layers[l_idx]
                if not hasattr(layer, "self_attn"):
                    continue
                self._qsa_call_step[l_idx] = 0
                self._qsa_pos_counter[l_idx] = 0
                self._install_p3_qsa_channel_hook(
                    layer.self_attn,
                    l_idx=l_idx,
                    mode=q_mode,
                    param=q_val_f,
                    seed=seed,
                    record_tel=record_tel,
                )

        # DeltaNet channel mask mode
        dn_modes = [
            ("threshold", cfg.get("deltanet_z_threshold")),
            ("rand_matched", cfg.get("deltanet_rand_matched_thresh")),
            ("pregate_mag_matched", cfg.get("deltanet_pregate_mag_matched_thresh")),
        ]
        active_dn = [(m, v) for m, v in dn_modes if v is not None]
        if len(active_dn) > 1:
            raise ValueError(f"Only one DeltaNet channel mask mode may be active at once, got {active_dn}")

        if active_dn:
            d_mode, d_val = active_dn[0]
            d_val_f = float(d_val)
            all_dn = [i for i, l in enumerate(layers) if getattr(l, "layer_type", None) == "linear_attention"]
            target_dn = set(cfg.get("deltanet_z_layers") if cfg.get("deltanet_z_layers") is not None else all_dn)
            self._dn_mask_tracker = _MaskTelemetryTracker(mode=f"dn_{d_mode}")
            for l_idx in sorted(target_dn):
                if l_idx in skip_dn or l_idx >= len(layers):
                    continue
                layer = layers[l_idx]
                if not hasattr(layer, "linear_attn"):
                    continue
                self._dn_call_step[l_idx] = 0
                self._dn_pos_counter[l_idx] = 0
                self._install_p3_dn_channel_hook(
                    layer.linear_attn.norm,
                    l_idx=l_idx,
                    mode=d_mode,
                    param=d_val_f,
                    seed=seed,
                    record_tel=record_tel,
                )

    def _install_p3_qsa_channel_hook(
        self,
        sa_mod: nn.Module,
        *,
        l_idx: int,
        mode: str,
        param: float,
        seed: int,
        record_tel: bool,
    ) -> None:
        ctx = self

        def _qsa_channel_hook(
            self_sa,
            _orig_call,
            x: mx.array,
            mask: mx.array | str | None = None,
            cache: Any | None = None,
        ):
            B, S, _ = x.shape
            kv_cache, idx_cache = (cache[0], cache[1]) if cache is not None else (None, None)
            offset = kv_cache.offset if kv_cache is not None else 0

            q, gate = mx.split(self_sa.q_proj(x).reshape(B, S, self_sa.n_heads, -1), 2, axis=-1)
            gate = gate.reshape(B, S, -1)
            q = self_sa.q_norm(q).transpose(0, 2, 1, 3)
            k = self_sa.k_norm(
                self_sa.k_proj(x).reshape(B, S, self_sa.n_kv_heads, -1)
            ).transpose(0, 2, 1, 3)
            v = self_sa.v_proj(x).reshape(B, S, self_sa.n_kv_heads, -1).transpose(0, 2, 1, 3)
            q, k = self_sa.rope(q, offset=offset), self_sa.rope(k, offset=offset)

            if kv_cache is not None:
                k, v = kv_cache.update_and_fetch(k, v)

            selection = self_sa.indexer(x, idx_cache)
            quantized = hasattr(kv_cache, "bits")
            kv_len = (k[0] if quantized else k).shape[2]
            sparse = (
                selection is not None
                and self_sa.sparse_attention
                and not self_sa.training
                and not quantized
                and (S == 1 or (B == 1 and kv_len >= self_sa._min_context(q, k, v)))
            )
            if sparse:
                keys, values = (kv_cache.keys, kv_cache.values) if kv_cache is not None else (k, v)
                out = self_sa._sparse_attention(q, keys, values, *selection)
            else:
                if selection is not None:
                    from mlx_lm.models.qwen4_exp.layers import _key_mask

                    mask = _key_mask(*selection, kv_len)
                elif kv_cache is not None:
                    kv_cache.keys = mx.depends(kv_cache.keys, (idx_cache.keys, idx_cache.values))
                out = scaled_dot_product_attention(
                    q, k, v, cache=kv_cache, scale=self_sa.scale, mask=mask
                )

            out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
            gate_sig = mx.sigmoid(gate)

            call_step = ctx._qsa_call_step.get(l_idx, 0)
            pos_off = offset if kv_cache is not None else ctx._qsa_pos_counter.get(l_idx, 0)
            ctx._qsa_call_step[l_idx] = call_step + 1
            ctx._qsa_pos_counter[l_idx] = (
                (int(pos_off) if not isinstance(pos_off, mx.array) else 0) + S
            )

            if mode == "threshold":
                real_drop = gate_sig < param
                drop_mask = real_drop
            elif mode == "rand_matched":
                real_drop = gate_sig < param
                k_zero = mx.sum(real_drop.astype(mx.int32), axis=-1)
                drop_mask = make_matched_random_channel_mask(
                    k_zero=k_zero,
                    num_channels=int(gate_sig.shape[-1]),
                    seed=seed,
                    item_idx=ctx._item_idx,
                    layer_idx=l_idx,
                    call_step=call_step,
                    pos_offset=pos_off,
                )
            elif mode == "pregate_mag_matched":
                real_drop = gate_sig < param
                k_zero = mx.sum(real_drop.astype(mx.int32), axis=-1)
                drop_mask = make_pregate_mag_matched_channel_mask(k_zero, out)
            elif mode == "drop_top_frac":
                drop_mask = make_top_frac_channel_mask(gate_sig, param)
                real_drop = drop_mask
            elif mode == "drop_rand_frac":
                C = int(gate_sig.shape[-1])
                k_val = _resolve_frac_k(C, param)
                drop_mask = make_rand_frac_channel_mask(
                    gate_sig,
                    param,
                    seed=seed,
                    item_idx=ctx._item_idx,
                    layer_idx=l_idx,
                    call_step=call_step,
                    pos_offset=pos_off,
                )
                real_drop = mx.broadcast_to(
                    mx.arange(C, dtype=mx.int32)[None, None, :] < mx.array(k_val, dtype=mx.int32),
                    (B, S, C),
                )
            else:
                raise ValueError(f"Unknown QSA channel mask mode: {mode!r}")

            if record_tel and ctx._qsa_mask_tracker is not None:
                ctx._qsa_mask_tracker.record(l_idx, real_drop, drop_mask)

            gate_sig = mx.where(drop_mask, mx.array(0, dtype=gate_sig.dtype), gate_sig)
            return self_sa.o_proj(out * gate_sig)

        self._chain_module_hook(sa_mod, _qsa_channel_hook)

    def _install_p3_dn_channel_hook(
        self,
        norm_mod: nn.Module,
        *,
        l_idx: int,
        mode: str,
        param: float,
        seed: int,
        record_tel: bool,
    ) -> None:
        ctx = self

        def _dn_channel_hook(self_norm, _orig_call, x: mx.array, gate: mx.array):
            out = mx.fast.rms_norm(x, self_norm.weight, eps=self_norm.eps)
            gate_f = gate.astype(mx.float32)
            sig_f = mx.sigmoid(gate_f)
            act_g = sig_f if self_norm.activation == "sigmoid" else nn.silu(gate_f)

            B, S = int(gate_f.shape[0]), int(gate_f.shape[1])
            real_drop_flat = (sig_f < param).reshape(B, S, -1)

            call_step = ctx._dn_call_step.get(l_idx, 0)
            pos_off = ctx._dn_pos_counter.get(l_idx, 0)
            ctx._dn_call_step[l_idx] = call_step + 1
            ctx._dn_pos_counter[l_idx] = pos_off + S

            if mode == "threshold":
                drop_flat = real_drop_flat
            elif mode == "rand_matched":
                k_zero = mx.sum(real_drop_flat.astype(mx.int32), axis=-1)
                drop_flat = make_matched_random_channel_mask(
                    k_zero=k_zero,
                    num_channels=int(real_drop_flat.shape[-1]),
                    seed=seed,
                    item_idx=ctx._item_idx,
                    layer_idx=l_idx,
                    call_step=call_step,
                    pos_offset=pos_off,
                )
            elif mode == "pregate_mag_matched":
                k_zero = mx.sum(real_drop_flat.astype(mx.int32), axis=-1)
                drop_flat = make_pregate_mag_matched_channel_mask(k_zero, out.reshape(B, S, -1))
            else:
                raise ValueError(f"Unknown DeltaNet channel mask mode: {mode!r}")

            if record_tel and ctx._dn_mask_tracker is not None:
                ctx._dn_mask_tracker.record(l_idx, real_drop_flat, drop_flat)

            drop_mask = drop_flat.reshape(gate_f.shape)
            act_g = mx.where(drop_mask, mx.array(0.0, dtype=mx.float32), act_g)
            return (out * act_g).astype(x.dtype)

        self._chain_module_hook(norm_mod, _dn_channel_hook)

    def get_mask_telemetry(self) -> dict[str, Any]:
        """Return exact channel sparsity & per-token parity telemetry for active QSA/DeltaNet masks."""
        out: dict[str, Any] = {}
        if self._qsa_mask_tracker is not None:
            out["qsa"] = self._qsa_mask_tracker.summarize()
        if self._dn_mask_tracker is not None:
            out["deltanet"] = self._dn_mask_tracker.summarize()
        return out

    # ------------------------------------------------------------------
    # P3 Extension C: L0..39 4-Stream Spike Telemetry
    # ------------------------------------------------------------------
    def _install_stream_spike_hooks(self) -> None:
        bb = self._backbone()
        hc = int(getattr(bb, "hc", 4))
        d = int(getattr(bb.hyper_connection_mixer, "d", 2048))
        layers = self._layers()
        ctx = self

        for l_idx, layer in enumerate(layers):
            def _make_spike_hook(_l_idx: int):
                def _spike_hook(self_layer, orig_call, h: mx.array, *args, **kwargs):
                    h_out = orig_call(self_layer, h, *args, **kwargs)
                    dom = ctx._spike_domain
                    ci = ctx._spike_chunk_idx

                    hs = h_out[0].reshape(-1, hc, d).astype(mx.float32)  # (S, hc, d)
                    S = int(hs.shape[0])
                    abs_hs = mx.abs(hs)
                    flat_abs = abs_hs.transpose(1, 0, 2).reshape(hc, S * d)
                    flat_signed = hs.transpose(1, 0, 2).reshape(hc, S * d)
                    flat_idx = mx.argmax(flat_abs, axis=-1)
                    max_abs = mx.take_along_axis(flat_abs, flat_idx[:, None], axis=-1)[:, 0]
                    signed_val = mx.take_along_axis(flat_signed, flat_idx[:, None], axis=-1)[:, 0]

                    # Explicit target probes: Math (chunk=0, pos=1, s=2) & Python (chunk=0, pos=0, s=0)
                    probe_m_idx = probe_m_val = probe_p_idx = probe_p_val = None
                    eval_list = [flat_idx, max_abs, signed_val]
                    if dom == "math" and ci == 0 and S > 1 and hc > 2:
                        vec_m = hs[1, 2, :]
                        probe_m_idx = mx.argmax(mx.abs(vec_m))
                        probe_m_val = vec_m[probe_m_idx]
                        eval_list.extend([probe_m_idx, probe_m_val])
                    if dom == "python" and ci == 0 and S > 0 and hc > 0:
                        vec_p = hs[0, 0, :]
                        probe_p_idx = mx.argmax(mx.abs(vec_p))
                        probe_p_val = vec_p[probe_p_idx]
                        eval_list.extend([probe_p_idx, probe_p_val])

                    mx.eval(*eval_list)

                    dom_store = ctx._spike_per_domain.setdefault(dom, {})
                    ly_store = dom_store.setdefault(
                        _l_idx,
                        {
                            "stream_peaks": [
                                {
                                    "chunk": -1,
                                    "pos": -1,
                                    "stream": s,
                                    "channel": -1,
                                    "val": 0.0,
                                    "max_abs": -1.0,
                                }
                                for s in range(hc)
                            ]
                        },
                    )
                    idx_list = flat_idx.tolist()
                    ma_list = max_abs.tolist()
                    sv_list = signed_val.tolist()
                    for s in range(hc):
                        cur_ma = float(ma_list[s])
                        if cur_ma > ly_store["stream_peaks"][s]["max_abs"]:
                            fi = int(idx_list[s])
                            ly_store["stream_peaks"][s] = {
                                "chunk": ci,
                                "pos": fi // d,
                                "stream": s,
                                "channel": fi % d,
                                "val": round(float(sv_list[s]), 4),
                                "max_abs": round(cur_ma, 4),
                            }

                    if probe_m_idx is not None and probe_m_val is not None:
                        mv = float(probe_m_val.item())
                        ctx._spike_target_probes["math_c0_pos1_s2"][_l_idx] = {
                            "layer": _l_idx,
                            "chunk": 0,
                            "pos": 1,
                            "stream": 2,
                            "channel": int(probe_m_idx.item()),
                            "val": round(mv, 4),
                            "max_abs": round(abs(mv), 4),
                        }
                    if probe_p_idx is not None and probe_p_val is not None:
                        pv = float(probe_p_val.item())
                        ctx._spike_target_probes["python_c0_pos0_s0"][_l_idx] = {
                            "layer": _l_idx,
                            "chunk": 0,
                            "pos": 0,
                            "stream": 0,
                            "channel": int(probe_p_idx.item()),
                            "val": round(pv, 4),
                            "max_abs": round(abs(pv), 4),
                        }
                    return h_out

                return _spike_hook

            self._chain_module_hook(layer, _make_spike_hook(l_idx))

    def summarize_stream_spikes(self) -> dict[str, Any]:
        """Summarize L0..N-1 per-stream `max|h|` and exact Math/Python target probe peaks."""
        per_domain_out: dict[str, Any] = {}
        for dom, layers_map in self._spike_per_domain.items():
            per_layer_out: dict[str, Any] = {}
            global_peak: dict[str, Any] | None = None
            for l_idx in sorted(layers_map.keys()):
                peaks = layers_map[l_idx]["stream_peaks"]
                per_layer_out[str(l_idx)] = {
                    "stream_max_abs": [p["max_abs"] for p in peaks],
                    "stream_peaks": peaks,
                }
                for p in peaks:
                    if global_peak is None or p["max_abs"] > global_peak["max_abs"]:
                        global_peak = {"layer": l_idx, **p}
            per_domain_out[dom] = {
                "global_peak": global_peak,
                "per_layer": per_layer_out,
            }

        probes_out: dict[str, Any] = {}
        for pname, lmap in self._spike_target_probes.items():
            ordered = [lmap[l] for l in sorted(lmap.keys())]
            peak_entry = max(ordered, key=lambda x: x["max_abs"]) if ordered else None
            probes_out[pname] = {
                "peak": peak_entry,
                "per_layer": {str(e["layer"]): e for e in ordered},
            }

        return {
            "per_domain": per_domain_out,
            "target_probes": probes_out,
        }

    # ------------------------------------------------------------------
    # P3 Extension D: Passive Gate Census + ShortGPT BI + attn_delta_ratio
    # ------------------------------------------------------------------
    def _install_passive_gate_census_hooks(self) -> None:
        layers = self._layers()
        ctx = self

        for l_idx, layer in enumerate(layers):
            ltype = getattr(layer, "layer_type", None)
            self._census_layers[l_idx] = {
                "layer_idx": l_idx,
                "layer_type": ltype,
                "gate_acc": _GateDistributionAccumulator(hist_max=1.0),
                "bi_sum": 0.0,
                "bi_count": 0,
                "delta_ratio_sum": 0.0,
                "delta_ratio_count": 0,
            }

            # 1. DecoderLayer hook -> ShortGPT Block Influence (1 - cos_in_out)
            def _make_bi_hook(_l_idx: int):
                def _bi_hook(self_layer, orig_call, h: mx.array, *args, **kwargs):
                    h_out = orig_call(self_layer, h, *args, **kwargs)
                    h0 = h.astype(mx.float32)
                    h1 = h_out.astype(mx.float32)
                    dot = mx.sum(h0 * h1, axis=-1)
                    n0 = mx.sqrt(mx.maximum(mx.sum(h0 * h0, axis=-1), 1e-12))
                    n1 = mx.sqrt(mx.maximum(mx.sum(h1 * h1, axis=-1), 1e-12))
                    bi = 1.0 - (dot / (n0 * n1))
                    s_bi = mx.sum(bi)
                    mx.eval(s_bi)
                    rec = ctx._census_layers[_l_idx]
                    rec["bi_sum"] += float(s_bi.item())
                    rec["bi_count"] += int(bi.size)
                    return h_out

                return _bi_hook

            self._chain_module_hook(layer, _make_bi_hook(l_idx))

            # 2. Sub-layer delta ratio & gate distribution (100% bit-exact untouched!)
            if ltype == "full_attention" and hasattr(layer, "self_attn"):
                sa = layer.self_attn
                n_heads = int(sa.n_heads)

                def _make_qsa_ratio_hook(_l_idx: int):
                    def _ratio_hook(self_sa, orig_call, x: mx.array, *args, **kwargs):
                        out = orig_call(self_sa, x, *args, **kwargs)
                        xf = x.astype(mx.float32)
                        of = out.astype(mx.float32)
                        r = mx.sqrt(mx.sum(of * of, axis=-1)) / mx.maximum(
                            mx.sqrt(mx.sum(xf * xf, axis=-1)), 1e-8
                        )
                        sr = mx.sum(r)
                        mx.eval(sr)
                        rec = ctx._census_layers[_l_idx]
                        rec["delta_ratio_sum"] += float(sr.item())
                        rec["delta_ratio_count"] += int(r.size)
                        return out

                    return _ratio_hook

                def _make_qproj_hook(_l_idx: int, _nh: int):
                    def _qp_hook(self_qp, orig_call, x: mx.array):
                        out = orig_call(self_qp, x)
                        B, S = int(out.shape[0]), int(out.shape[1])
                        _, gate = mx.split(out.reshape(B, S, _nh, -1), 2, axis=-1)
                        gs = mx.sigmoid(gate.astype(mx.float32))
                        mx.eval(gs)
                        ctx._census_layers[_l_idx]["gate_acc"].update(np.array(gs, dtype=np.float32))
                        return out

                    return _qp_hook

                self._chain_module_hook(sa, _make_qsa_ratio_hook(l_idx))
                self._chain_module_hook(sa.q_proj, _make_qproj_hook(l_idx, n_heads))

            elif ltype == "linear_attention" and hasattr(layer, "linear_attn"):
                dn = layer.linear_attn

                def _make_dn_ratio_hook(_l_idx: int):
                    def _ratio_hook(self_dn, orig_call, x: mx.array, *args, **kwargs):
                        out = orig_call(self_dn, x, *args, **kwargs)
                        xf = x.astype(mx.float32)
                        of = out.astype(mx.float32)
                        r = mx.sqrt(mx.sum(of * of, axis=-1)) / mx.maximum(
                            mx.sqrt(mx.sum(xf * xf, axis=-1)), 1e-8
                        )
                        sr = mx.sum(r)
                        mx.eval(sr)
                        rec = ctx._census_layers[_l_idx]
                        rec["delta_ratio_sum"] += float(sr.item())
                        rec["delta_ratio_count"] += int(r.size)
                        return out

                    return _ratio_hook

                def _make_dn_norm_hook(_l_idx: int):
                    def _norm_hook(self_norm, orig_call, x: mx.array, gate: mx.array):
                        gs = mx.sigmoid(gate.astype(mx.float32))
                        mx.eval(gs)
                        ctx._census_layers[_l_idx]["gate_acc"].update(np.array(gs, dtype=np.float32))
                        return orig_call(self_norm, x, gate)

                    return _norm_hook

                self._chain_module_hook(dn, _make_dn_ratio_hook(l_idx))
                self._chain_module_hook(dn.norm, _make_dn_norm_hook(l_idx))

    def summarize_passive_census(self) -> dict[str, Any]:
        """Summarize per-layer passive gate selectivity, ShortGPT BI, and attn_delta_ratio."""
        out: dict[str, Any] = {}
        for l_idx in sorted(self._census_layers.keys()):
            rec = self._census_layers[l_idx]
            g_stats = rec["gate_acc"].summarize()
            out[str(l_idx)] = {
                "layer_idx": l_idx,
                "layer_type": rec["layer_type"],
                "gate_mean": g_stats["mean"],
                "gate_std": g_stats["std"],
                "frac_lt_01": g_stats["frac_lt_01"],
                "p99": g_stats["p99"],
                "p99_over_mean": g_stats["p99_over_mean"],
                "std_over_mean": g_stats["std_over_mean"],
                "gini": g_stats["gini"],
                "block_influence": round(rec["bi_sum"] / max(1, rec["bi_count"]), 6),
                "attn_delta_ratio": round(
                    rec["delta_ratio_sum"] / max(1, rec["delta_ratio_count"]), 6
                ),
            }
        return out


# ---------------------------------------------------------------------------
# 5. Claim 4: Reversible `Qwen35HookContext` (MoE 35B-A3B & Dense BF16 4B)
# ---------------------------------------------------------------------------
class Qwen35HookContext:
    """
    Context-managed reversible intervention & passive-census registry for
    `mlx_lm.models.qwen3_5.Model` (works identically for both MoE
    `Qwen3.5-35B-A3B-4bit` and dense BF16 `Qwen3.5-4B`).

    Supports:
      - `passive_census=True`: records Attention (`sigmoid(gate)`) and DeltaNet
        (`sigmoid(z)` AND `|silu(z)|`), plus ShortGPT Block Influence (`1 - cos_in_out`)
        and `attn_delta_ratio` — 100% bit-exact untouched outputs.
      - `skip_attn_layers`: returns zeros while updating `KVCache` cleanly on `fa_idx`.
      - `skip_dn_layers`: returns zeros while advancing `ArraysCache` cleanly.
      - Attention channel denoising & controls: `attn_gate_threshold`,
        `attn_rand_matched_thresh`, `attn_pregate_mag_matched_thresh`.
      - DeltaNet channel denoising & controls:
          * PRIMARY: `dn_abs_silu_z_threshold` (`|silu(z)| < thresh`),
            `dn_abs_silu_rand_matched_thresh`, `dn_abs_silu_pregate_mag_matched_thresh`.
          * SECONDARY: `dn_sigmoid_z_threshold` (`sigmoid(z) < thresh`, preserving
            `nn.silu(z)` on surviving channels — never zeroing all `z < 0`!),
            `dn_rand_matched_thresh`.
    """

    def __init__(self, model: nn.Module, config_dict: dict[str, Any] | None = None):
        self.model = model
        self.config: dict[str, Any] = dict(config_dict or {})
        self._active: bool = False
        self._patched_classes: dict[type, Any] = {}
        self._hooked_modules: list[nn.Module] = []

        self._item_idx: int = 0
        self._attn_call_step: dict[int, int] = {}
        self._attn_pos_counter: dict[int, int] = {}
        self._dn_call_step: dict[int, int] = {}
        self._dn_pos_counter: dict[int, int] = {}

        self._attn_mask_tracker: _MaskTelemetryTracker | None = None
        self._dn_mask_tracker: _MaskTelemetryTracker | None = None
        self._census_layers: dict[int, dict[str, Any]] = {}

    def _lm(self) -> nn.Module:
        m = getattr(self.model, "model", self.model)
        return getattr(m, "language_model", m)

    def _layers(self) -> list[nn.Module]:
        return list(self._lm().layers)

    def _register_module_hook(self, mod: nn.Module, hook_fn: Callable[..., Any]) -> None:
        cls = mod.__class__
        if cls not in self._patched_classes:
            orig_call = cls.__call__
            self._patched_classes[cls] = orig_call

            def _dispatch(self_mod, *args, _orig=orig_call, **kwargs):
                fn = getattr(self_mod, "_q35_p3_hook", None)
                if fn is not None:
                    return fn(self_mod, _orig, *args, **kwargs)
                return _orig(self_mod, *args, **kwargs)

            cls.__call__ = _dispatch

        prev = getattr(mod, "_q35_p3_hook", None)
        if prev is None:
            mod._q35_p3_hook = hook_fn
            self._hooked_modules.append(mod)
        else:
            def _composed(self_mod, orig_call, *args, _prev=prev, _cur=hook_fn, **kwargs):
                def _call_prev(sm, *a, **kw):
                    return _prev(sm, orig_call, *a, **kw)

                return _cur(self_mod, _call_prev, *args, **kwargs)

            mod._q35_p3_hook = _composed

    def reset_state(self, *, item_idx: int = 0) -> None:
        if self._attn_mask_tracker is not None:
            self._attn_mask_tracker.flush()
        if self._dn_mask_tracker is not None:
            self._dn_mask_tracker.flush()
        self._item_idx = int(item_idx)
        for k in list(self._attn_call_step.keys()):
            self._attn_call_step[k] = 0
            self._attn_pos_counter[k] = 0
        for k in list(self._dn_call_step.keys()):
            self._dn_call_step[k] = 0
            self._dn_pos_counter[k] = 0

    def reset_telemetry(self) -> None:
        if self._attn_mask_tracker is not None:
            self._attn_mask_tracker.reset()
        if self._dn_mask_tracker is not None:
            self._dn_mask_tracker.reset()
        for rec in self._census_layers.values():
            rec["bi_sum"] = 0.0
            rec["bi_count"] = 0
            rec["delta_ratio_sum"] = 0.0
            rec["delta_ratio_count"] = 0
            if rec.get("attn_gate_acc") is not None:
                rec["attn_gate_acc"] = _GateDistributionAccumulator(hist_max=1.0)
            if rec.get("dn_sig_acc") is not None:
                rec["dn_sig_acc"] = _GateDistributionAccumulator(hist_max=1.0)
            if rec.get("dn_abs_silu_acc") is not None:
                rec["dn_abs_silu_acc"] = _GateDistributionAccumulator(hist_max=_SILU_HIST_MAX)

    def __enter__(self) -> "Qwen35HookContext":
        if self._active:
            return self
        try:
            self._install_all()
            self._active = True
            self.reset_state()
            return self
        except Exception:
            self.restore()
            raise

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.restore()
        return False

    def restore(self) -> None:
        try:
            if self._attn_mask_tracker is not None:
                try:
                    self._attn_mask_tracker.flush()
                except Exception:
                    pass
            if self._dn_mask_tracker is not None:
                try:
                    self._dn_mask_tracker.flush()
                except Exception:
                    pass
            for mod in self._hooked_modules:
                if hasattr(mod, "_q35_p3_hook"):
                    delattr(mod, "_q35_p3_hook")
            self._hooked_modules.clear()

            for cls, orig_call in self._patched_classes.items():
                cls.__call__ = orig_call
            self._patched_classes.clear()
        finally:
            self._active = False
            clear_mem()

    def _install_all(self) -> None:
        cfg = self.config
        lm = self._lm()
        layers = self._layers()
        fa_idx = getattr(lm, "fa_idx", None)
        seed = int(cfg.get("seed", DEFAULT_SEED))
        record_tel = bool(cfg.get("record_mask_telemetry", True))

        skip_attn = set(cfg.get("skip_attn_layers") or ())
        skip_dn = set(cfg.get("skip_dn_layers") or ())

        # 1. Layer skips
        for l_idx, layer in enumerate(layers):
            if l_idx in skip_attn:
                if getattr(layer, "is_linear", True):
                    raise ValueError(f"Qwen3.5 layer {l_idx} is linear (DeltaNet), not full Attention")
                is_fa = l_idx == fa_idx

                def _make_skip_attn(_is_fa: bool):
                    def _skip_attn(self_attn, _orig_call, x: mx.array, mask=None, cache=None):
                        if cache is not None and _is_fa:
                            B, L, _ = x.shape
                            dummy = mx.zeros(
                                (B, self_attn.num_key_value_heads, L, self_attn.head_dim),
                                dtype=x.dtype,
                            )
                            cache.update_and_fetch(dummy, dummy)
                        return mx.zeros_like(x)

                    return _skip_attn

                self._register_module_hook(layer.self_attn, _make_skip_attn(is_fa))

            if l_idx in skip_dn:
                if not getattr(layer, "is_linear", False):
                    raise ValueError(f"Qwen3.5 layer {l_idx} is full Attention, not linear (DeltaNet)")

                def _skip_dn(self_dn, _orig_call, inputs: mx.array, mask=None, cache=None):
                    if cache is not None:
                        cache.advance(inputs.shape[1])
                    return mx.zeros_like(inputs)

                self._register_module_hook(layer.linear_attn, _skip_dn)

        # 2. Attention channel denoising / matched controls
        attn_modes = [
            ("threshold", cfg.get("attn_gate_threshold")),
            ("rand_matched", cfg.get("attn_rand_matched_thresh")),
            ("pregate_mag_matched", cfg.get("attn_pregate_mag_matched_thresh")),
        ]
        active_attn = [(m, v) for m, v in attn_modes if v is not None]
        if len(active_attn) > 1:
            raise ValueError(f"Only one Qwen3.5 Attention mask mode allowed, got {active_attn}")

        if active_attn:
            a_mode, a_val = active_attn[0]
            a_thr = float(a_val)
            all_attn = [i for i, l in enumerate(layers) if not getattr(l, "is_linear", False)]
            target_attn = set(cfg.get("attn_layers") if cfg.get("attn_layers") is not None else all_attn)
            self._attn_mask_tracker = _MaskTelemetryTracker(mode=f"q35_attn_{a_mode}")
            for l_idx in sorted(target_attn):
                if l_idx in skip_attn or l_idx >= len(layers):
                    continue
                layer = layers[l_idx]
                if getattr(layer, "is_linear", False):
                    continue
                self._attn_call_step[l_idx] = 0
                self._attn_pos_counter[l_idx] = 0
                self._install_attn_mask_hook(
                    layer.self_attn,
                    l_idx=l_idx,
                    mode=a_mode,
                    thresh=a_thr,
                    seed=seed,
                    record_tel=record_tel,
                )

        # 3. DeltaNet channel denoising / matched controls (PRIMARY: |silu(z)|, SECONDARY: sigmoid(z))
        dn_modes = [
            ("abs_silu_threshold", cfg.get("dn_abs_silu_z_threshold")),
            ("abs_silu_rand_matched", cfg.get("dn_abs_silu_rand_matched_thresh")),
            ("abs_silu_pregate_mag_matched", cfg.get("dn_abs_silu_pregate_mag_matched_thresh")),
            ("sigmoid_threshold", cfg.get("dn_sigmoid_z_threshold")),
            ("sigmoid_rand_matched", cfg.get("dn_rand_matched_thresh")),
        ]
        active_dn = [(m, v) for m, v in dn_modes if v is not None]
        if len(active_dn) > 1:
            raise ValueError(f"Only one Qwen3.5 DeltaNet mask mode allowed, got {active_dn}")

        if active_dn:
            d_mode, d_val = active_dn[0]
            d_thr = float(d_val)
            all_dn = [i for i, l in enumerate(layers) if getattr(l, "is_linear", False)]
            target_dn = set(cfg.get("dn_layers") if cfg.get("dn_layers") is not None else all_dn)
            self._dn_mask_tracker = _MaskTelemetryTracker(mode=f"q35_dn_{d_mode}")
            for l_idx in sorted(target_dn):
                if l_idx in skip_dn or l_idx >= len(layers):
                    continue
                layer = layers[l_idx]
                if not getattr(layer, "is_linear", False):
                    continue
                self._dn_call_step[l_idx] = 0
                self._dn_pos_counter[l_idx] = 0
                self._install_dn_mask_hook(
                    layer.linear_attn.norm,
                    l_idx=l_idx,
                    mode=d_mode,
                    thresh=d_thr,
                    seed=seed,
                    record_tel=record_tel,
                )

        # 4. Passive census (100% non-invasive, bit-exact)
        if bool(cfg.get("passive_census", False)):
            self._install_passive_census_hooks()

    def _install_attn_mask_hook(
        self,
        sa_mod: nn.Module,
        *,
        l_idx: int,
        mode: str,
        thresh: float,
        seed: int,
        record_tel: bool,
    ) -> None:
        ctx = self

        def _attn_hook(self_attn, _orig_call, x: mx.array, mask=None, cache=None):
            B, L, _ = x.shape
            q_proj_output = self_attn.q_proj(x)
            queries, gate = mx.split(
                q_proj_output.reshape(B, L, self_attn.num_attention_heads, -1), 2, axis=-1
            )
            gate = gate.reshape(B, L, -1)

            keys, values = self_attn.k_proj(x), self_attn.v_proj(x)
            queries = self_attn.q_norm(queries).transpose(0, 2, 1, 3)
            keys = self_attn.k_norm(
                keys.reshape(B, L, self_attn.num_key_value_heads, -1)
            ).transpose(0, 2, 1, 3)
            values = values.reshape(B, L, self_attn.num_key_value_heads, -1).transpose(0, 2, 1, 3)

            offset = cache.offset if cache is not None else 0
            if cache is not None:
                queries = self_attn.rope(queries, offset=offset)
                keys = self_attn.rope(keys, offset=offset)
                keys, values = cache.update_and_fetch(keys, values)
            else:
                queries = self_attn.rope(queries)
                keys = self_attn.rope(keys)

            output = scaled_dot_product_attention(
                queries, keys, values, cache=cache, scale=self_attn.scale, mask=mask
            )
            output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)

            gate_sig = mx.sigmoid(gate)
            real_drop = gate_sig < thresh

            call_step = ctx._attn_call_step.get(l_idx, 0)
            pos_off = offset if cache is not None else ctx._attn_pos_counter.get(l_idx, 0)
            ctx._attn_call_step[l_idx] = call_step + 1
            ctx._attn_pos_counter[l_idx] = (
                (int(pos_off) if not isinstance(pos_off, mx.array) else 0) + L
            )

            if mode == "threshold":
                drop_mask = real_drop
            elif mode == "rand_matched":
                k_zero = mx.sum(real_drop.astype(mx.int32), axis=-1)
                drop_mask = make_matched_random_channel_mask(
                    k_zero=k_zero,
                    num_channels=int(gate_sig.shape[-1]),
                    seed=seed,
                    item_idx=ctx._item_idx,
                    layer_idx=l_idx,
                    call_step=call_step,
                    pos_offset=pos_off,
                )
            elif mode == "pregate_mag_matched":
                k_zero = mx.sum(real_drop.astype(mx.int32), axis=-1)
                drop_mask = make_pregate_mag_matched_channel_mask(k_zero, output)
            else:
                raise ValueError(f"Unknown Qwen3.5 Attention mask mode: {mode!r}")

            if record_tel and ctx._attn_mask_tracker is not None:
                ctx._attn_mask_tracker.record(l_idx, real_drop, drop_mask)

            gate_sig = mx.where(drop_mask, mx.array(0, dtype=gate_sig.dtype), gate_sig)
            return self_attn.o_proj(output * gate_sig)

        self._register_module_hook(sa_mod, _attn_hook)

    def _install_dn_mask_hook(
        self,
        norm_mod: nn.Module,
        *,
        l_idx: int,
        mode: str,
        thresh: float,
        seed: int,
        record_tel: bool,
    ) -> None:
        ctx = self

        def _dn_norm_hook(self_norm, _orig_call, hidden_states: mx.array, gate: mx.array | None = None):
            x = mx.fast.rms_norm(hidden_states, self_norm.weight, self_norm.eps)
            if gate is None:
                return x.astype(hidden_states.dtype)

            gate_f = gate.astype(mx.float32)
            sig_f = mx.sigmoid(gate_f)
            silu_f = nn.silu(gate_f)

            B, S = int(gate_f.shape[0]), int(gate_f.shape[1])
            sig_lt_flat = (sig_f < thresh).reshape(B, S, -1)
            abs_silu_lt_flat = (mx.abs(silu_f) < thresh).reshape(B, S, -1)

            if mode.startswith("abs_silu"):
                real_drop_flat = abs_silu_lt_flat
                aux_flat = sig_lt_flat
            else:
                real_drop_flat = sig_lt_flat
                aux_flat = abs_silu_lt_flat

            call_step = ctx._dn_call_step.get(l_idx, 0)
            pos_off = ctx._dn_pos_counter.get(l_idx, 0)
            ctx._dn_call_step[l_idx] = call_step + 1
            ctx._dn_pos_counter[l_idx] = pos_off + S

            if mode in ("abs_silu_threshold", "sigmoid_threshold"):
                drop_flat = real_drop_flat
            elif mode in ("abs_silu_rand_matched", "sigmoid_rand_matched"):
                k_zero = mx.sum(real_drop_flat.astype(mx.int32), axis=-1)
                drop_flat = make_matched_random_channel_mask(
                    k_zero=k_zero,
                    num_channels=int(real_drop_flat.shape[-1]),
                    seed=seed,
                    item_idx=ctx._item_idx,
                    layer_idx=l_idx,
                    call_step=call_step,
                    pos_offset=pos_off,
                )
            elif mode == "abs_silu_pregate_mag_matched":
                k_zero = mx.sum(real_drop_flat.astype(mx.int32), axis=-1)
                drop_flat = make_pregate_mag_matched_channel_mask(k_zero, x.reshape(B, S, -1))
            else:
                raise ValueError(f"Unknown Qwen3.5 DeltaNet mask mode: {mode!r}")

            if record_tel and ctx._dn_mask_tracker is not None:
                ctx._dn_mask_tracker.record(
                    l_idx, real_drop_flat, drop_flat, aux_drop_flat=aux_flat
                )

            # CRITICAL: Preserve nn.silu(z) on ALL surviving channels (never replace with sigmoid!)
            drop_mask = drop_flat.reshape(gate_f.shape)
            act_g = mx.where(drop_mask, mx.array(0.0, dtype=mx.float32), silu_f)
            return (x.astype(mx.float32) * act_g).astype(hidden_states.dtype)

        self._register_module_hook(norm_mod, _dn_norm_hook)

    def _install_passive_census_hooks(self) -> None:
        layers = self._layers()
        ctx = self

        for l_idx, layer in enumerate(layers):
            is_lin = bool(getattr(layer, "is_linear", False))
            self._census_layers[l_idx] = {
                "layer_idx": l_idx,
                "is_linear": is_lin,
                "bi_sum": 0.0,
                "bi_count": 0,
                "delta_ratio_sum": 0.0,
                "delta_ratio_count": 0,
                "attn_gate_acc": _GateDistributionAccumulator(hist_max=1.0) if not is_lin else None,
                "dn_sig_acc": _GateDistributionAccumulator(hist_max=1.0) if is_lin else None,
                "dn_abs_silu_acc": (
                    _GateDistributionAccumulator(hist_max=_SILU_HIST_MAX) if is_lin else None
                ),
            }

            # DecoderLayer ShortGPT BI (1 - cos_in_out)
            def _make_bi_hook(_l_idx: int):
                def _bi_hook(self_layer, orig_call, x: mx.array, *args, **kwargs):
                    out = orig_call(self_layer, x, *args, **kwargs)
                    x0 = x.astype(mx.float32)
                    x1 = out.astype(mx.float32)
                    dot = mx.sum(x0 * x1, axis=-1)
                    n0 = mx.sqrt(mx.maximum(mx.sum(x0 * x0, axis=-1), 1e-12))
                    n1 = mx.sqrt(mx.maximum(mx.sum(x1 * x1, axis=-1), 1e-12))
                    bi = 1.0 - (dot / (n0 * n1))
                    s_bi = mx.sum(bi)
                    mx.eval(s_bi)
                    rec = ctx._census_layers[_l_idx]
                    rec["bi_sum"] += float(s_bi.item())
                    rec["bi_count"] += int(bi.size)
                    return out

                return _bi_hook

            self._register_module_hook(layer, _make_bi_hook(l_idx))

            if not is_lin:
                sa = layer.self_attn
                n_heads = int(sa.num_attention_heads)

                def _make_sa_ratio(_l_idx: int):
                    def _ratio(self_sa, orig_call, x: mx.array, *args, **kwargs):
                        out = orig_call(self_sa, x, *args, **kwargs)
                        xf = x.astype(mx.float32)
                        of = out.astype(mx.float32)
                        r = mx.sqrt(mx.sum(of * of, axis=-1)) / mx.maximum(
                            mx.sqrt(mx.sum(xf * xf, axis=-1)), 1e-8
                        )
                        sr = mx.sum(r)
                        mx.eval(sr)
                        rec = ctx._census_layers[_l_idx]
                        rec["delta_ratio_sum"] += float(sr.item())
                        rec["delta_ratio_count"] += int(r.size)
                        return out

                    return _ratio

                def _make_qp_obs(_l_idx: int, _nh: int):
                    def _obs(self_qp, orig_call, x: mx.array):
                        out = orig_call(self_qp, x)
                        B, L = int(out.shape[0]), int(out.shape[1])
                        _, gate = mx.split(out.reshape(B, L, _nh, -1), 2, axis=-1)
                        gs = mx.sigmoid(gate.astype(mx.float32))
                        mx.eval(gs)
                        ctx._census_layers[_l_idx]["attn_gate_acc"].update(
                            np.array(gs, dtype=np.float32)
                        )
                        return out

                    return _obs

                self._register_module_hook(sa, _make_sa_ratio(l_idx))
                self._register_module_hook(sa.q_proj, _make_qp_obs(l_idx, n_heads))
            else:
                dn = layer.linear_attn

                def _make_dn_ratio(_l_idx: int):
                    def _ratio(self_dn, orig_call, inputs: mx.array, *args, **kwargs):
                        out = orig_call(self_dn, inputs, *args, **kwargs)
                        xf = inputs.astype(mx.float32)
                        of = out.astype(mx.float32)
                        r = mx.sqrt(mx.sum(of * of, axis=-1)) / mx.maximum(
                            mx.sqrt(mx.sum(xf * xf, axis=-1)), 1e-8
                        )
                        sr = mx.sum(r)
                        mx.eval(sr)
                        rec = ctx._census_layers[_l_idx]
                        rec["delta_ratio_sum"] += float(sr.item())
                        rec["delta_ratio_count"] += int(r.size)
                        return out

                    return _ratio

                def _make_dn_norm_obs(_l_idx: int):
                    def _obs(self_norm, orig_call, hidden_states: mx.array, gate: mx.array | None = None):
                        if gate is not None:
                            gf = gate.astype(mx.float32)
                            sig = mx.sigmoid(gf)
                            abs_silu = mx.abs(nn.silu(gf))
                            mx.eval(sig, abs_silu)
                            rec = ctx._census_layers[_l_idx]
                            rec["dn_sig_acc"].update(np.array(sig, dtype=np.float32))
                            rec["dn_abs_silu_acc"].update(np.array(abs_silu, dtype=np.float32))
                        return orig_call(self_norm, hidden_states, gate)

                    return _obs

                self._register_module_hook(dn, _make_dn_ratio(l_idx))
                self._register_module_hook(dn.norm, _make_dn_norm_obs(l_idx))

    def get_mask_telemetry(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self._attn_mask_tracker is not None:
            out["attn"] = self._attn_mask_tracker.summarize()
        if self._dn_mask_tracker is not None:
            aux_lbl = (
                "sigmoid_z_lt_thresh"
                if "abs_silu" in self._dn_mask_tracker.mode
                else "abs_silu_z_lt_thresh"
            )
            out["deltanet"] = self._dn_mask_tracker.summarize(aux_label=aux_lbl)
        return out

    def summarize_census(self) -> dict[str, Any]:
        """Summarize passive Qwen3.5 gate census across all layers."""
        layers_out: dict[str, Any] = {}
        for l_idx in sorted(self._census_layers.keys()):
            rec = self._census_layers[l_idx]
            entry: dict[str, Any] = {
                "layer_idx": l_idx,
                "is_linear": rec["is_linear"],
                "block_influence": round(rec["bi_sum"] / max(1, rec["bi_count"]), 6),
                "attn_delta_ratio": round(
                    rec["delta_ratio_sum"] / max(1, rec["delta_ratio_count"]), 6
                ),
            }
            if not rec["is_linear"]:
                st = rec["attn_gate_acc"].summarize()
                entry.update(
                    {
                        "attn_gate_mean": st["mean"],
                        "attn_gate_std": st["std"],
                        "attn_gate_lt_01": st["frac_lt_01"],
                        "attn_gate_p99": st["p99"],
                        "attn_gate_p99_over_mean": st["p99_over_mean"],
                        "attn_gate_std_over_mean": st["std_over_mean"],
                        "attn_gate_gini": st["gini"],
                    }
                )
            else:
                st_sig = rec["dn_sig_acc"].summarize()
                st_silu = rec["dn_abs_silu_acc"].summarize()
                entry.update(
                    {
                        "dn_sigmoid_z_mean": st_sig["mean"],
                        "dn_sigmoid_z_std": st_sig["std"],
                        "dn_sigmoid_z_lt_01": st_sig["frac_lt_01"],
                        "dn_abs_silu_z_mean": st_silu["mean"],
                        "dn_abs_silu_z_std": st_silu["std"],
                        "dn_abs_silu_z_lt_01": st_silu["frac_lt_01"],
                        "dn_abs_silu_z_p99": st_silu["p99"],
                        "dn_abs_silu_z_p99_over_mean": st_silu["p99_over_mean"],
                        "dn_abs_silu_z_std_over_mean": st_silu["std_over_mean"],
                        "dn_abs_silu_z_gini": st_silu["gini"],
                    }
                )
            layers_out[str(l_idx)] = entry
        return {"layers": layers_out}


def select_qwen35_extreme_layers(
    census: dict[str, Any],
    *,
    top_k: int = 2,
    exclude_l0: bool = True,
    dn_metric: str = "abs_silu",
) -> dict[str, list[int]]:
    """
    Zero-cherry-picking deterministic selection of top-`top_k` quietest (`max frac_lt_01`,
    tie-break `min mean`) and top-`top_k` widest-open (`min frac_lt_01`, tie-break `max mean`)
    Attention layers and DeltaNet layers (excluding L0).
    Automatically shrinks `k_eff = min(top_k, max(1, n // 2))` if fewer than `2*top_k` layers exist
    so quiet and open sets are always disjoint.
    """
    layers_map = census["layers"] if "layers" in census else census
    attn_entries = []
    dn_entries = []
    for k, v in layers_map.items():
        l_idx = int(v.get("layer_idx", int(k)))
        if exclude_l0 and l_idx == 0:
            continue
        if v.get("is_linear", False):
            dn_entries.append((l_idx, v))
        else:
            attn_entries.append((l_idx, v))

    def _pick(
        entries: list[tuple[int, dict[str, Any]]],
        lt_key: str,
        mean_key: str,
    ) -> tuple[list[int], list[int]]:
        if not entries:
            return [], []
        n = len(entries)
        k_eff = min(int(top_k), max(1, n // 2)) if n >= 2 else 1
        quiet_sorted = sorted(
            entries,
            key=lambda kv: (-float(kv[1].get(lt_key, 0.0)), float(kv[1].get(mean_key, 0.0)), kv[0]),
        )
        quiet_ids = [kv[0] for kv in quiet_sorted[:k_eff]]
        quiet_set = set(quiet_ids)
        rem = [kv for kv in entries if kv[0] not in quiet_set] if n >= 2 else entries
        open_sorted = sorted(
            rem,
            key=lambda kv: (float(kv[1].get(lt_key, 0.0)), -float(kv[1].get(mean_key, 0.0)), kv[0]),
        )
        open_ids = [kv[0] for kv in open_sorted[:k_eff]]
        return quiet_ids, open_ids

    q_attn, o_attn = _pick(attn_entries, "attn_gate_lt_01", "attn_gate_mean")

    use_abs_silu = dn_metric == "abs_silu" and any(
        "dn_abs_silu_z_lt_01" in v for _, v in dn_entries
    )
    if use_abs_silu:
        q_dn, o_dn = _pick(dn_entries, "dn_abs_silu_z_lt_01", "dn_abs_silu_z_mean")
    else:
        q_dn, o_dn = _pick(dn_entries, "dn_sigmoid_z_lt_01", "dn_sigmoid_z_mean")

    q_dn_sig, o_dn_sig = _pick(dn_entries, "dn_sigmoid_z_lt_01", "dn_sigmoid_z_mean")

    return {
        "quiet_attn_layers": q_attn,
        "open_attn_layers": o_attn,
        "quiet_dn_layers": q_dn,
        "open_dn_layers": o_dn,
        "quiet_dn_layers_sigmoid": q_dn_sig,
        "open_dn_layers_sigmoid": o_dn_sig,
        "dn_selection_metric": "abs_silu" if use_abs_silu else "sigmoid",
    }


# ---------------------------------------------------------------------------
# 6. Tokenizer & Chat-Template Helpers
# ---------------------------------------------------------------------------
def _apply_chat_template_safe(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    enable_thinking: bool = False,
) -> str:
    """Format chat prompt with `enable_thinking=False`, falling back cleanly on toy tokenizers."""
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except (TypeError, ValueError, AttributeError):
                pass
        except (ValueError, AttributeError):
            # e.g. chat_template is None or minimal mock wrapper
            pass
    parts = [f"{m['role']}: {m['content']}" for m in messages]
    parts.append("assistant:")
    return "\n".join(parts)


def _encode_prompt_ids(tokenizer: Any, text: str) -> list[int]:
    """Encode prompt matching `mlx_lm.generate.stream_generate` special-token rules."""
    bos = getattr(tokenizer, "bos_token", None)
    add_special = bos is None or not text.startswith(bos)
    try:
        return list(tokenizer.encode(text, add_special_tokens=add_special))
    except TypeError:
        return list(tokenizer.encode(text))


def _reset_hook_ctx(hook_ctx: Any | None, item_idx: int) -> None:
    if hook_ctx is None:
        return
    try:
        hook_ctx.reset_state(item_idx=item_idx)
    except TypeError:
        hook_ctx.reset_state()


# ---------------------------------------------------------------------------
# 7. Evaluators: Full + `pos >= 2` PPL, GSM8K, NIAH, and ARC-Challenge
# ---------------------------------------------------------------------------
def eval_domains_ppl_with_pos2(
    model: nn.Module,
    chunks_by_domain: dict[str, list[list[int]]],
    *,
    hook_ctx: Any | None = None,
    domains: Sequence[str] = ("english", "math", "python"),
    chunk_indices: Sequence[int] | None = None,
    baseline_ref: dict[str, float] | None = None,
    baseline_pos2_ref: dict[str, float] | None = None,
    ple_cache: PrefillPLECache | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Evaluate raw-text next-token PPL (`logits[:, :-1, :]` vs `tokens[:, 1:]`)
    with exact Pass-1/Pass-2 parity AND separate `pos >= 2` PPL (`nll[:, 2:]`,
    strictly excluding input positions 0 and 1!) alongside `pos01` NLL (`nll[:, :2]`).
    """
    entered_hook = False
    if hook_ctx is not None and not getattr(hook_ctx, "_active", False):
        hook_ctx.__enter__()
        entered_hook = True

    use_ple_cache = ple_cache
    if use_ple_cache is not None and hook_ctx is not None:
        if getattr(hook_ctx, "_saved_ple_emb", None) is not None or (
            isinstance(getattr(hook_ctx, "config", None), dict)
            and (
                hook_ctx.config.get("ple_zero_table_mode") is not None
                or hook_ctx.config.get("ple_replacement_emb") is not None
                or hook_ctx.config.get("ple_mode") == "no_ple"
            )
        ):
            use_ple_cache = None

    ple_ctx = use_ple_cache.wrap(model) if use_ple_cache is not None else None
    if ple_ctx is not None:
        ple_ctx.__enter__()

    try:
        with _maybe_wired_limit(model):
            results: dict[str, Any] = {}
            for dom_idx, dom in enumerate(domains):
                if dom not in chunks_by_domain:
                    continue
                t0 = time.perf_counter()
                all_chunks = chunks_by_domain[dom]
                sel_idx = (
                    list(chunk_indices) if chunk_indices is not None else list(range(len(all_chunks)))
                )

                nll_sum = 0.0
                tok_count = 0
                nll_pos2_sum = 0.0
                tok_pos2_count = 0
                nll_pos01_sum = 0.0
                tok_pos01_count = 0
                per_chunk: list[dict[str, Any]] = []

                for step_i, ci in enumerate(sel_idx):
                    ch = all_chunks[ci]
                    _reset_hook_ctx(hook_ctx, item_idx=dom_idx * 1000 + int(ci))
                    if hook_ctx is not None and hasattr(hook_ctx, "set_spike_context"):
                        hook_ctx.set_spike_context(domain=dom, chunk_idx=int(ci))

                    ids = mx.array([ch], dtype=mx.int32)
                    logits = model(ids, cache=None)[:, :-1, :].astype(mx.float32)  # (1, S-1, V)
                    tgt = mx.array([ch[1:]], dtype=mx.int32)
                    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                    nll = -mx.take_along_axis(logp, tgt[..., None], axis=-1)[..., 0]  # (1, S-1)

                    s_full = mx.sum(nll)
                    s_pos01 = mx.sum(nll[:, :2])
                    c_len = int(nll.shape[1])
                    if c_len > 2:
                        s_pos2 = mx.sum(nll[:, 2:])
                        mx.eval(s_full, s_pos01, s_pos2)
                        c_nll_pos2 = float(s_pos2.item())
                        c_toks_pos2 = c_len - 2
                    else:
                        mx.eval(s_full, s_pos01)
                        c_nll_pos2 = 0.0
                        c_toks_pos2 = 0

                    c_nll = float(s_full.item())
                    c_nll_01 = float(s_pos01.item())
                    c_toks_01 = min(2, c_len)

                    nll_sum += c_nll
                    tok_count += c_len
                    nll_pos2_sum += c_nll_pos2
                    tok_pos2_count += c_toks_pos2
                    nll_pos01_sum += c_nll_01
                    tok_pos01_count += c_toks_01

                    per_chunk.append(
                        {
                            "chunk_idx": int(ci),
                            "nll_sum": round(c_nll, 6),
                            "tokens": c_len,
                            "mean_nll": round(c_nll / max(1, c_len), 6),
                            "ppl": round(math.exp(min(c_nll / max(1, c_len), 700.0)), 4),
                            "pos_ge_2_nll_sum": round(c_nll_pos2, 6),
                            "pos_ge_2_tokens": c_toks_pos2,
                            "pos_ge_2_ppl": (
                                round(math.exp(min(c_nll_pos2 / max(1, c_toks_pos2), 700.0)), 4)
                                if c_toks_pos2 > 0
                                else None
                            ),
                            "pos01_nll_sum": round(c_nll_01, 6),
                            "pos01_tokens": c_toks_01,
                        }
                    )
                    del ids, logits, tgt, logp, nll, s_full, s_pos01
                    mx.clear_cache()

                mean_nll = nll_sum / max(1, tok_count)
                ppl = math.exp(min(mean_nll, 700.0))
                mean_nll_pos2 = nll_pos2_sum / max(1, tok_pos2_count) if tok_pos2_count > 0 else 0.0
                ppl_pos2 = (
                    math.exp(min(mean_nll_pos2, 700.0)) if tok_pos2_count > 0 else ppl
                )
                mean_nll_01 = nll_pos01_sum / max(1, tok_pos01_count) if tok_pos01_count > 0 else 0.0

                entry: dict[str, Any] = {
                    "ppl": round(ppl, 4),
                    "mean_nll": round(mean_nll, 4),
                    "tokens_evaluated": tok_count,
                    "pos_ge_2_ppl": round(ppl_pos2, 4),
                    "pos_ge_2_mean_nll": round(mean_nll_pos2, 4),
                    "pos_ge_2_tokens": tok_pos2_count,
                    "pos01_mean_nll": round(mean_nll_01, 4),
                    "pos01_tokens": tok_pos01_count,
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    "per_chunk": per_chunk,
                }
                if baseline_ref is not None and dom in baseline_ref:
                    entry["delta_ppl"] = round(ppl - float(baseline_ref[dom]), 4)
                if baseline_pos2_ref is not None and dom in baseline_pos2_ref:
                    entry["delta_pos_ge_2_ppl"] = round(ppl_pos2 - float(baseline_pos2_ref[dom]), 4)
                results[dom] = entry

                if verbose:
                    d_s = f" (d={entry['delta_ppl']:+.4f})" if "delta_ppl" in entry else ""
                    print(
                        f"    [ppl] {dom}: {entry['ppl']}{d_s} "
                        f"[pos>=2: {entry['pos_ge_2_ppl']}] ({tok_count} tok, {entry['elapsed_sec']}s)",
                        flush=True,
                    )
            return results
    finally:
        if ple_ctx is not None:
            ple_ctx.__exit__(None, None, None)
        if entered_hook and hook_ctx is not None:
            hook_ctx.__exit__(None, None, None)


def eval_gsm8k_p3(
    model: nn.Module,
    tokenizer: Any,
    *,
    n: int = 200,
    max_tokens: int = 384,
    hook_ctx: Any | None = None,
    check_baseline_floor: bool = False,
    problems: Sequence[dict[str, Any]] | None = None,
    existing_records: Sequence[dict[str, Any]] | None = None,
    prior_elapsed_sec: float = 0.0,
    cache_limit_bytes: int = CACHE_LIMIT_BYTES,
    progress_prefix: str = "",
    on_checkpoint: Callable[[dict[str, Any]], None] | None = None,
    checkpoint_every: int = 50,
) -> dict[str, Any]:
    """
    Greedy GSM8K evaluator (`enable_thinking=False`, `sampler=None`,
    `cache_limit_bytes=2 GiB`, `reset_state` + `mx.clear_cache()` per item)
    with flushed live `[i/N]` progress and seamless `existing_records` extension.
    """
    from mlx_lm.generate import generate

    mx.set_cache_limit(cache_limit_bytes)

    if problems is None:
        from datasets import load_dataset

        gsm = load_dataset("openai/gsm8k", "main", split="test")
        probs = [gsm[i] for i in range(n)]
    else:
        probs = list(problems)[:n]

    records: list[dict[str, Any]] = []
    start_idx = 0
    if existing_records:
        records = [dict(r) for r in existing_records[: len(probs)]]
        start_idx = len(records)
        if records and all("idx" in r for r in records):
            got_ids = [r["idx"] for r in records]
            if got_ids != list(range(start_idx)):
                raise ValueError(
                    f"existing_records idx prefix mismatch: expected 0..{start_idx - 1}, got {got_ids[:5]}..{got_ids[-5:]}"
                )

    correct = sum(1 for r in records if r.get("ok", False))
    prior_elapsed = max(0.0, float(prior_elapsed_sec))
    t0 = time.perf_counter()

    entered_hook = False
    if hook_ctx is not None and not getattr(hook_ctx, "_active", False):
        hook_ctx.__enter__()
        entered_hook = True

    try:
        total = len(probs)
        for idx in range(start_idx, total):
            prob = probs[idx]
            _reset_hook_ctx(hook_ctx, item_idx=idx)
            prompt = _apply_chat_template_safe(
                tokenizer,
                [
                    {
                        "role": "system",
                        "content": (
                            "Solve the math problem step by step concisely. "
                            "End your response with '#### <number>'."
                        ),
                    },
                    {"role": "user", "content": prob["question"]},
                ],
                enable_thinking=False,
            )
            resp = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                verbose=False,
                sampler=None,
            )
            pred = extract_gsm8k_num(resp)
            gold = extract_gsm8k_num(prob["answer"])
            ok = False
            if pred is not None and gold is not None:
                try:
                    ok = abs(float(pred) - float(gold)) < 1e-4
                except ValueError:
                    ok = False
            correct += int(ok)
            records.append({"idx": idx, "gold": gold, "pred": pred, "ok": ok})
            mx.clear_cache()

            done = idx + 1
            elapsed = time.perf_counter() - t0
            total_elapsed = round(prior_elapsed + elapsed, 2)
            acc_run = 100.0 * correct / done
            tag = f"{progress_prefix} " if progress_prefix else ""
            print(
                f"    [gsm8k] {tag}[{done}/{total}] ok={int(ok)} "
                f"running={correct}/{done} ({acc_run:.2f}%) elapsed={total_elapsed:.1f}s",
                flush=True,
            )

            if on_checkpoint is not None and checkpoint_every > 0 and (done % checkpoint_every == 0) and done < total:
                on_checkpoint(
                    {
                        "correct": correct,
                        "total": done,
                        "target_total": total,
                        "acc": round(correct / max(1, done), 6),
                        "acc_pct": round(acc_run, 2),
                        "elapsed_sec": total_elapsed,
                        "records": list(records),
                        "complete": False,
                    }
                )

        acc_pct = round(100.0 * correct / max(1, total), 2)
        if check_baseline_floor and total > 0 and acc_pct < 50.0:
            raise RuntimeError(
                f"GSM8K baseline accuracy {correct}/{total} ({acc_pct:.2f}%) is below 50% sanity floor"
            )
        return {
            "correct": correct,
            "total": total,
            "acc": round(correct / max(1, total), 6),
            "acc_pct": acc_pct,
            "elapsed_sec": round(prior_elapsed + (time.perf_counter() - t0), 2),
            "records": records,
            "complete": True,
        }
    finally:
        if entered_hook and hook_ctx is not None:
            hook_ctx.__exit__(None, None, None)


# ---------------------------------------------------------------------------
# 8. Synthetic Passkey NIAH Builder (`60` Single-Key + `60` 2-Key Distractor) & Grader
# ---------------------------------------------------------------------------
# Curated digit-free vocabulary pools (>10M unique grammatical prose sentences!)
_NIAH_ROLES: tuple[str, ...] = (
    "botanists", "cartographers", "geologists", "oceanographers", "archivists",
    "astronomers", "meteorologists", "engineers", "historians", "ecologists",
    "linguists", "architects", "surveyors", "hydrologists", "glaciologists",
    "ornithologists", "acoustic researchers", "materials scientists", "agronomists",
    "restorers", "curators", "optical physicists", "forestry observers", "mariners",
)
_NIAH_REGIONS: tuple[str, ...] = (
    "northern fjords", "highland plateaus", "coastal estuaries", "limestone caverns",
    "alpine valleys", "tidal marshes", "basalt ridges", "arid basins",
    "river deltas", "volcanic islands", "temperate rainforests", "peat bogs",
    "alluvial plains", "granite cliffs", "subarctic tundra", "sandstone canyons",
    "coral atolls", "meadow watersheds", "glacial moraines", "estuarine lagoons",
    "steppe grasslands", "cedar groves", "harbor breakwaters", "salt flats",
)
_NIAH_VERBS: tuple[str, ...] = (
    "cataloged", "measured", "documented", "mapped", "examined",
    "monitored", "recorded", "calibrated", "surveyed", "compared",
    "verified", "archived", "inspected", "evaluated", "traced",
    "classified", "observed", "sampled", "analyzed", "reconstructed",
)
_NIAH_OBJECTS: tuple[str, ...] = (
    "sediment layers", "wind currents", "mineral veins", "lichen colonies",
    "tide patterns", "timber joints", "ceramic shards", "barometric shifts",
    "pollen grains", "quartz crystals", "migratory flocks", "drainage channels",
    "canopy shadows", "driftwood rings", "fog densities", "thermal plumes",
    "kelp forests", "magnetic anomalies", "acoustic echoes", "frost formations",
    "soil horizons", "masonry arches", "freshwater springs", "meadow grasses",
)
_NIAH_INSTRUMENTS: tuple[str, ...] = (
    "brass sextants", "mercury barometers", "glass hygrometers", "copper plumb lines",
    "pendulum clocks", "calibrated compasses", "parchment ledgers", "quartz prisms",
    "surveyor transits", "cedar measuring rods", "ceramic rain gauges", "canvas anemometers",
    "silvered mirrors", "optical rangefinders", "linen field maps", "steel calipers",
    "acoustic tuning forks", "glass thermometers", "iron weights", "wooden astrolabes",
)
_NIAH_SEASONS: tuple[str, ...] = (
    "early spring", "late autumn", "midwinter", "midsummer",
    "dawn mist", "evening twilight", "dry monsoon intervals", "equinox tides",
    "clear morning air", "post-storm calm", "quiet winter afternoons", "cool mountain mornings",
)
_NIAH_OUTCOMES: tuple[str, ...] = (
    "consistent seasonal drift across adjacent ridges",
    "gradual weathering along exposed stone faces",
    "subtle shifts in local humidity and airflow",
    "remarkably stable stratification beneath the surface",
    "slow recovery of native vegetation after rainfall",
    "distinct refraction patterns across shallow water",
    "uniform grain density throughout the lower terrace",
    "gentle oscillation in coastal water temperature",
    "predictable erosion along the eastern embankment",
    "minimal thermal variance inside shaded alcoves",
    "clear acoustic resonance across the open basin",
    "steady mineral deposition near cold springs",
    "balanced moisture retention within clay subsoils",
    "gradual alignment of loose pebbles downstream",
    "repeatable shadow angles along the courtyard wall",
    "quiet settling of fine dust during calm nights",
)
_NIAH_ADJECTIVES: tuple[str, ...] = (
    "weathered", "sheltered", "elevated", "narrow", "sunlit", "misty",
    "layered", "ancient", "remote", "winding", "tranquil", "rugged",
    "terracotta", "mossy", "crystalline", "porous", "compact", "broad",
)
_NIAH_TEMPLATES: tuple[str, ...] = (
    "During {season}, {role} working near the {adj} {region} {verb} {obj} with {inst}, noting {outcome}.",
    "Across the {adj} {region}, visiting {role} carefully {verb} {obj} using {inst} and reported {outcome}.",
    "Field notes from {season} describe how {role} in the {region} {verb} {obj}, revealing {outcome}.",
    "Using {inst} along the {adj} {region}, {role} repeatedly {verb} {obj} to verify {outcome}.",
    "In {season}, independent {role} stationed beside the {region} {verb} {obj} and confirmed {outcome}.",
    "Detailed journals kept by {role} near the {adj} {region} show they {verb} {obj} while tracking {outcome}.",
    "Before {season} ended, {role} brought {inst} into the {region} and {verb} {obj}, highlighting {outcome}.",
    "While crossing the {adj} {region}, {role} patiently {verb} {obj} with {inst}, observing {outcome}.",
)
_NIAH_SHORT_TEMPLATES: tuple[str, ...] = (
    "Nearby {role} {verb} {adj} {obj}.",
    "Quiet {season} air crossed the {adj} {region}.",
    "Inspectors checked {inst} beside the {region}.",
    "Local {role} noted {adj} {obj} nearby.",
)


def _sample_unique_sentence(
    rng: np.random.Generator,
    seen: set[str],
    *,
    short: bool = False,
) -> str:
    templates = _NIAH_SHORT_TEMPLATES if short else _NIAH_TEMPLATES
    for _ in range(128):
        tpl = templates[int(rng.integers(0, len(templates)))]
        sent = tpl.format(
            season=_NIAH_SEASONS[int(rng.integers(0, len(_NIAH_SEASONS)))],
            role=_NIAH_ROLES[int(rng.integers(0, len(_NIAH_ROLES)))],
            adj=_NIAH_ADJECTIVES[int(rng.integers(0, len(_NIAH_ADJECTIVES)))],
            region=_NIAH_REGIONS[int(rng.integers(0, len(_NIAH_REGIONS)))],
            verb=_NIAH_VERBS[int(rng.integers(0, len(_NIAH_VERBS)))],
            obj=_NIAH_OBJECTS[int(rng.integers(0, len(_NIAH_OBJECTS)))],
            inst=_NIAH_INSTRUMENTS[int(rng.integers(0, len(_NIAH_INSTRUMENTS)))],
            outcome=_NIAH_OUTCOMES[int(rng.integers(0, len(_NIAH_OUTCOMES)))],
        )
        if sent not in seen:
            seen.add(sent)
            return sent
    # Deterministic unique fallback if somehow exhausted (still digit-free)
    fallback = (
        f"Additional observation by {_NIAH_ROLES[len(seen) % len(_NIAH_ROLES)]} "
        f"recorded calm conditions across the {_NIAH_REGIONS[(len(seen) // 3) % len(_NIAH_REGIONS)]}."
    )
    seen.add(fallback)
    return fallback


def _fill_sentences_to_token_budget(
    tokenizer: Any,
    rng: np.random.Generator,
    seen: set[str],
    target_tokens: int,
    *,
    tol: int = 12,
) -> list[str]:
    """Generate unique non-repeating prose sentences whose tokenized length hits `target_tokens`."""
    if target_tokens <= 0:
        return []

    first_sent = _sample_unique_sentence(rng, seen, short=False)
    est_per_sent = max(4, len(_encode_prompt_ids(tokenizer, first_sent)))
    sents: list[str] = [first_sent]
    approx_n = max(0, int(target_tokens / max(6.0, float(est_per_sent))) - 1)
    for _ in range(approx_n):
        sents.append(_sample_unique_sentence(rng, seen, short=False))

    def _cur_len(lst: list[str]) -> int:
        if not lst:
            return 0
        return len(_encode_prompt_ids(tokenizer, " ".join(lst)))

    cur = _cur_len(sents)
    # Coarse add/trim
    while cur < target_tokens - tol:
        gap = target_tokens - cur
        use_short = gap < max(20, est_per_sent)
        step = max(1, int(gap / max(8.0, float(est_per_sent)))) if not use_short else 1
        for _ in range(step):
            sents.append(_sample_unique_sentence(rng, seen, short=use_short))
        cur = _cur_len(sents)

    while cur > target_tokens + tol and len(sents) > 1:
        excess = cur - target_tokens
        drop_n = max(1, int(excess / max(10.0, float(est_per_sent))))
        drop_n = min(drop_n, len(sents) - 1)
        del sents[-drop_n:]
        cur = _cur_len(sents)

    # Fine tune with short sentences if slightly under
    while cur < target_tokens - tol:
        cand = _sample_unique_sentence(rng, seen, short=True)
        cand_len = _cur_len(sents + [cand])
        if abs(cand_len - target_tokens) < abs(cur - target_tokens):
            sents.append(cand)
            cur = cand_len
        else:
            break
    return sents


def build_niah_trials(
    tokenizer: Any,
    *,
    lengths: Sequence[int] = DEFAULT_NIAH_LENGTHS,
    depths: Sequence[float] = DEFAULT_NIAH_DEPTHS,
    trials_per_len: int = 40,
    distractor_frac: float = 0.5,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """
    Build deterministic synthetic Passkey NIAH trials across `(lengths x depths)`:
      - Default: `lengths=(1024, 4096, 8192)`, `depths=(0.1, 0.3, 0.5, 0.7, 0.9)`,
        `trials_per_len=40` (`8` per depth = `120` total: `60` single-key + `60` 2-key distractor).
      - Varied non-repeating digit-free prose filler sentences (0 duplicates per trial).
      - Unique 5-digit passkey (`10000..99999`) inserted at `depth`, calibrated within `+-32`
        tokens of target `L` using the real `tokenizer`.
      - On 2-key distractor trials, a distinct 5-digit distractor code (`temporary lobby access code`)
        is inserted at a separated depth while the question asks specifically for the
        `secret archive passkey`.
    """
    rng = np.random.default_rng(int(seed))
    n_depths = len(depths)
    if n_depths == 0:
        raise ValueError("depths must be non-empty")

    # Distribute `trials_per_len` evenly across depths
    base_reps = int(trials_per_len) // n_depths
    rem_reps = int(trials_per_len) % n_depths
    reps_per_depth = [base_reps + (1 if di < rem_reps else 0) for di in range(n_depths)]

    system_msg = (
        "You are a precise assistant. Read the document carefully and answer with "
        "ONLY the 5-digit secret archive passkey."
    )
    question_str = (
        "Question: What is the 5-digit secret archive passkey mentioned in the document above? "
        "Answer with ONLY the 5-digit passkey."
    )

    used_passkeys: set[str] = set()

    def _next_passkey() -> str:
        while True:
            pk = str(int(rng.integers(10000, 100000)))
            if pk not in used_passkeys:
                used_passkeys.add(pk)
                return pk

    def _format_full(passage_text: str) -> str:
        user_content = f"Document:\n{passage_text}\n\n{question_str}"
        return _apply_chat_template_safe(
            tokenizer,
            [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_content},
            ],
            enable_thinking=False,
        )

    trials: list[dict[str, Any]] = []
    trial_idx = 0

    for target_len in lengths:
        t_len = int(target_len)
        for di, depth in enumerate(depths):
            d_val = float(depth)
            n_reps = reps_per_depth[di]
            n_distractor = int(round(n_reps * float(distractor_frac)))
            n_single = n_reps - n_distractor

            for rep in range(n_reps):
                is_distractor = rep >= n_single
                trial_type = "two_key_distractor" if is_distractor else "single_key"
                passkey = _next_passkey()
                distractor_key = _next_passkey() if is_distractor else None

                needle = (
                    f"Important notice: the secret archive passkey for this document is {passkey}."
                )
                distractor_sent = (
                    f"Operational log: the temporary lobby access code for visitors is {distractor_key}."
                    if is_distractor
                    else None
                )

                # Measure fixed template + needle (+ distractor) overhead
                bare_parts = [needle] + ([distractor_sent] if distractor_sent else [])
                overhead_toks = len(_encode_prompt_ids(tokenizer, _format_full(" ".join(bare_parts))))
                filler_budget = max(16, t_len - overhead_toks)

                seen: set[str] = set()
                if not is_distractor:
                    before_budget = int(round(filler_budget * d_val))
                    after_budget = max(0, filler_budget - before_budget)
                    before_sents = _fill_sentences_to_token_budget(tokenizer, rng, seen, before_budget)
                    after_sents = _fill_sentences_to_token_budget(tokenizer, rng, seen, after_budget)

                    # Final precision top-up / trim on after_sents (or before_sents) to hit +-32 tok
                    def _assemble(bs: list[str], af: list[str]) -> str:
                        chunks = []
                        if bs:
                            chunks.append(" ".join(bs))
                        chunks.append(needle)
                        if af:
                            chunks.append(" ".join(af))
                        return _format_full(" ".join(chunks))

                    prompt = _assemble(before_sents, after_sents)
                    actual_toks = len(_encode_prompt_ids(tokenizer, prompt))
                    for _ in range(16):
                        if abs(actual_toks - t_len) <= 24:
                            break
                        if actual_toks < t_len - 24:
                            after_sents.append(_sample_unique_sentence(rng, seen, short=True))
                        elif len(after_sents) > 1:
                            after_sents.pop()
                        elif len(before_sents) > 1:
                            before_sents.pop()
                        else:
                            break
                        prompt = _assemble(before_sents, after_sents)
                        actual_toks = len(_encode_prompt_ids(tokenizer, prompt))

                    before_only_toks = len(_encode_prompt_ids(tokenizer, " ".join(before_sents)))
                    filler_total_toks = max(
                        1,
                        before_only_toks + len(_encode_prompt_ids(tokenizer, " ".join(after_sents))),
                    )
                    actual_depth = before_only_toks / filler_total_toks
                    distractor_depth = None
                    used_filler_sents = before_sents + after_sents
                    filler_sentences_count = len(used_filler_sents)
                    unique_filler_count = len(set(used_filler_sents))
                else:
                    # Place distractor at a cleanly separated depth from target `d_val`
                    distractor_depth = 0.85 if d_val <= 0.45 else (0.15 if d_val >= 0.55 else 0.85)
                    if d_val < distractor_depth:
                        d1, d2 = d_val, distractor_depth
                        s1, s2 = needle, distractor_sent
                        target_is_first = True
                    else:
                        d1, d2 = distractor_depth, d_val
                        s1, s2 = distractor_sent, needle
                        target_is_first = False

                    b1 = int(round(filler_budget * d1))
                    b2 = int(round(filler_budget * (d2 - d1)))
                    b3 = max(0, filler_budget - b1 - b2)

                    seg1 = _fill_sentences_to_token_budget(tokenizer, rng, seen, b1)
                    seg2 = _fill_sentences_to_token_budget(tokenizer, rng, seen, b2)
                    seg3 = _fill_sentences_to_token_budget(tokenizer, rng, seen, b3)

                    def _assemble3(a: list[str], b: list[str], c: list[str]) -> str:
                        chunks = []
                        if a:
                            chunks.append(" ".join(a))
                        assert s1 is not None and s2 is not None
                        chunks.append(s1)
                        if b:
                            chunks.append(" ".join(b))
                        chunks.append(s2)
                        if c:
                            chunks.append(" ".join(c))
                        return _format_full(" ".join(chunks))

                    prompt = _assemble3(seg1, seg2, seg3)
                    actual_toks = len(_encode_prompt_ids(tokenizer, prompt))
                    for _ in range(16):
                        if abs(actual_toks - t_len) <= 24:
                            break
                        if actual_toks < t_len - 24:
                            seg3.append(_sample_unique_sentence(rng, seen, short=True))
                        elif len(seg3) > 1:
                            seg3.pop()
                        elif len(seg2) > 1:
                            seg2.pop()
                        else:
                            break
                        prompt = _assemble3(seg1, seg2, seg3)
                        actual_toks = len(_encode_prompt_ids(tokenizer, prompt))

                    t1 = len(_encode_prompt_ids(tokenizer, " ".join(seg1)))
                    t2 = len(_encode_prompt_ids(tokenizer, " ".join(seg2)))
                    t3 = len(_encode_prompt_ids(tokenizer, " ".join(seg3)))
                    ftot = max(1, t1 + t2 + t3)
                    actual_depth = (t1 / ftot) if target_is_first else ((t1 + t2) / ftot)
                    used_filler_sents = seg1 + seg2 + seg3
                    filler_sentences_count = len(used_filler_sents)
                    unique_filler_count = len(set(used_filler_sents))

                trials.append(
                    {
                        "trial_idx": trial_idx,
                        "target_len": t_len,
                        "actual_tokens": int(actual_toks),
                        "target_depth": d_val,
                        "actual_depth": round(float(actual_depth), 4),
                        "trial_type": trial_type,
                        "passkey": passkey,
                        "distractor_passkey": distractor_key,
                        "distractor_depth": distractor_depth,
                        "filler_sentences_count": filler_sentences_count,
                        "unique_filler_sentences": unique_filler_count,
                        "prompt": prompt,
                    }
                )
                trial_idx += 1

    return trials


_EXACT_5DIGIT_RE = re.compile(r"(?<![\d.\-])(\d{5})(?!\d)(?!\.\d)")


def grade_niah_response(response: str, passkey: str) -> tuple[str | None, bool]:
    """
    Strict exact 5-digit passkey grader:
      - Strips any `<think>...</think>` preamble if present.
      - Matches ONLY standalone 5-digit integers (rejects 4-digit partials, 6+-digit
        superstrings like `148291`/`482910`, and decimals like `48291.5`).
      - Rejects ambiguous/multi-guess responses containing >1 distinct 5-digit number.
    Returns `(extracted_pred_or_None, ok_bool)`.
    """
    seg = response.split("</think>")[-1] if "</think>" in response else response
    matches = _EXACT_5DIGIT_RE.findall(seg)
    if not matches:
        return None, False
    unique_matches = list(dict.fromkeys(matches))
    if len(unique_matches) > 1:
        # Reject hedging / spam containing multiple distinct 5-digit codes (e.g. distractor + target)
        return unique_matches[-1], False
    pred = unique_matches[0]
    return pred, (pred == str(passkey))


def eval_niah_greedy(
    model: nn.Module,
    tokenizer: Any,
    trials: Sequence[dict[str, Any]],
    *,
    max_tokens: int = 32,
    prefill_step_size: int = 512,
    hook_ctx: Any | None = None,
    cache_limit_bytes: int = CACHE_LIMIT_BYTES,
    progress_prefix: str = "",
) -> dict[str, Any]:
    """
    Evaluate synthetic Passkey NIAH greedily (`sampler=None`, `prefill_step_size=512`,
    `max_tokens=32`, `cache_limit_bytes=2 GiB`, `reset_state` + `mx.clear_cache()` per trial).
    """
    from mlx_lm.generate import generate

    mx.set_cache_limit(cache_limit_bytes)

    entered_hook = False
    if hook_ctx is not None and not getattr(hook_ctx, "_active", False):
        hook_ctx.__enter__()
        entered_hook = True

    records: list[dict[str, Any]] = []
    correct = 0
    total = len(trials)
    t0 = time.perf_counter()

    try:
        for i, trial in enumerate(trials):
            _reset_hook_ctx(hook_ctx, item_idx=int(trial.get("trial_idx", i)))
            resp = generate(
                model,
                tokenizer,
                prompt=trial["prompt"],
                max_tokens=max_tokens,
                verbose=False,
                sampler=None,
                prefill_step_size=prefill_step_size,
            )
            pred, ok = grade_niah_response(resp, trial["passkey"])
            correct += int(ok)
            records.append(
                {
                    "trial_idx": int(trial.get("trial_idx", i)),
                    "target_len": int(trial["target_len"]),
                    "actual_tokens": int(trial["actual_tokens"]),
                    "target_depth": float(trial["target_depth"]),
                    "actual_depth": float(trial["actual_depth"]),
                    "trial_type": str(trial.get("trial_type", "single_key")),
                    "passkey": str(trial["passkey"]),
                    "distractor_passkey": trial.get("distractor_passkey"),
                    "pred": pred,
                    "ok": ok,
                    "response_preview": resp[:120],
                }
            )
            mx.clear_cache()

            done = i + 1
            elapsed = time.perf_counter() - t0
            tag = f"{progress_prefix} " if progress_prefix else ""
            print(
                f"    [niah] {tag}[{done}/{total}] L={trial['target_len']} "
                f"d={trial['target_depth']} type={trial.get('trial_type', 'single')} "
                f"ok={int(ok)} running={correct}/{done} ({100.0 * correct / done:.1f}%) "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )

        # Stratified summaries: by_length, by_depth, by_trial_type
        by_length: dict[str, Any] = {}
        for L in sorted({r["target_len"] for r in records}):
            sub = [r for r in records if r["target_len"] == L]
            c_l = sum(1 for r in sub if r["ok"])
            bd: dict[str, Any] = {}
            for d in sorted({r["target_depth"] for r in sub}):
                sub_d = [r for r in sub if r["target_depth"] == d]
                c_d = sum(1 for r in sub_d if r["ok"])
                bd[str(d)] = {
                    "correct": c_d,
                    "total": len(sub_d),
                    "acc": round(c_d / max(1, len(sub_d)), 6),
                    "acc_pct": round(100.0 * c_d / max(1, len(sub_d)), 2),
                }
            by_length[str(L)] = {
                "correct": c_l,
                "total": len(sub),
                "acc": round(c_l / max(1, len(sub)), 6),
                "acc_pct": round(100.0 * c_l / max(1, len(sub)), 2),
                "by_depth": bd,
            }

        by_depth: dict[str, Any] = {}
        for d in sorted({r["target_depth"] for r in records}):
            sub = [r for r in records if r["target_depth"] == d]
            c_d = sum(1 for r in sub if r["ok"])
            by_depth[str(d)] = {
                "correct": c_d,
                "total": len(sub),
                "acc": round(c_d / max(1, len(sub)), 6),
                "acc_pct": round(100.0 * c_d / max(1, len(sub)), 2),
            }

        by_trial_type: dict[str, Any] = {}
        for tt in sorted({r["trial_type"] for r in records}):
            sub = [r for r in records if r["trial_type"] == tt]
            c_t = sum(1 for r in sub if r["ok"])
            by_trial_type[tt] = {
                "correct": c_t,
                "total": len(sub),
                "acc": round(c_t / max(1, len(sub)), 6),
                "acc_pct": round(100.0 * c_t / max(1, len(sub)), 2),
            }

        return {
            "correct": correct,
            "total": total,
            "acc": round(correct / max(1, total), 6),
            "acc_pct": round(100.0 * correct / max(1, total), 2),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "by_length": by_length,
            "by_depth": by_depth,
            "by_trial_type": by_trial_type,
            "records": records,
            "complete": True,
        }
    finally:
        if entered_hook and hook_ctx is not None:
            hook_ctx.__exit__(None, None, None)


# ---------------------------------------------------------------------------
# 9. Fast Zero-Decode ARC-Challenge Evaluator (1 Prefill Pass / Item)
# ---------------------------------------------------------------------------
_NUM_TO_LETTER: dict[str, str] = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}


def _normalize_arc_label(label: str) -> str:
    s = str(label).strip().upper()
    return _NUM_TO_LETTER.get(s, s)


def _choice_letter_token_ids(tokenizer: Any, letter: str) -> list[int]:
    ids: list[int] = []
    for cand in (letter, f" {letter}"):
        try:
            toks = list(tokenizer.encode(cand, add_special_tokens=False))
        except TypeError:
            toks = list(tokenizer.encode(cand))
        if len(toks) == 1:
            if toks[0] not in ids:
                ids.append(int(toks[0]))
    if not ids:
        # Fallback for unusual tokenizers: take last token of bare letter
        try:
            toks = list(tokenizer.encode(letter, add_special_tokens=False))
        except TypeError:
            toks = list(tokenizer.encode(letter))
        if toks:
            ids.append(int(toks[-1]))
    return ids


def eval_arc_challenge_logprob(
    model: nn.Module,
    tokenizer: Any,
    *,
    n: int = 200,
    hook_ctx: Any | None = None,
    problems: Sequence[dict[str, Any]] | None = None,
    cache_limit_bytes: int = CACHE_LIMIT_BYTES,
    progress_prefix: str = "",
) -> dict[str, Any]:
    """
    Fast zero-decode ARC-Challenge multiple-choice evaluator (`1` prefill pass per item):
    scores choice letters via exact next-token log-probabilities (`logsumexp` over
    `{tok(L), tok(' ' + L)}`), returning aligned binary `records` for paired McNemar.
    """
    mx.set_cache_limit(cache_limit_bytes)

    if problems is None:
        from datasets import load_dataset

        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
        probs = [ds[i] for i in range(min(n, len(ds)))]
    else:
        probs = list(problems)[:n]

    # Pre-resolve choice letter token IDs once
    letter_tok_cache: dict[str, list[int]] = {}
    for ch in ("A", "B", "C", "D", "E"):
        letter_tok_cache[ch] = _choice_letter_token_ids(tokenizer, ch)

    entered_hook = False
    if hook_ctx is not None and not getattr(hook_ctx, "_active", False):
        hook_ctx.__enter__()
        entered_hook = True

    records: list[dict[str, Any]] = []
    correct = 0
    total = len(probs)
    t0 = time.perf_counter()

    try:
        with _maybe_wired_limit(model):
            for idx, prob in enumerate(probs):
                _reset_hook_ctx(hook_ctx, item_idx=idx)
                raw_labels = prob["choices"]["label"]
                raw_texts = prob["choices"]["text"]
                norm_labels = [_normalize_arc_label(lb) for lb in raw_labels]
                gold = _normalize_arc_label(prob["answerKey"])

                lines = [f"Question: {prob['question']}", "Choices:"]
                for lb, txt in zip(norm_labels, raw_texts):
                    lines.append(f"{lb}. {txt}")
                lines.append("Answer with ONLY the single letter of the correct choice.")
                prompt = _apply_chat_template_safe(
                    tokenizer,
                    [
                        {
                            "role": "system",
                            "content": "You are a science assistant. Output ONLY the single answer letter (A, B, C, or D).",
                        },
                        {"role": "user", "content": "\n".join(lines)},
                    ],
                    enable_thinking=False,
                )
                tok_ids = _encode_prompt_ids(tokenizer, prompt)
                ids_mx = mx.array([tok_ids], dtype=mx.int32)
                logits = model(ids_mx, cache=None)[0, -1, :].astype(mx.float32)
                logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                mx.eval(logp)

                scores: dict[str, float] = {}
                for lb in norm_labels:
                    cids = letter_tok_cache.get(lb) or _choice_letter_token_ids(tokenizer, lb)
                    vals = [float(logp[cid].item()) for cid in cids if 0 <= cid < int(logp.shape[0])]
                    if not vals:
                        scores[lb] = -1e9
                    elif len(vals) == 1:
                        scores[lb] = vals[0]
                    else:
                        m_v = max(vals)
                        scores[lb] = m_v + math.log(sum(math.exp(v - m_v) for v in vals))

                pred = max(norm_labels, key=lambda lb: scores[lb]) if norm_labels else None
                ok = pred == gold
                correct += int(ok)
                records.append(
                    {
                        "idx": idx,
                        "id": str(prob.get("id", idx)),
                        "gold": gold,
                        "pred": pred,
                        "ok": ok,
                        "scores": {k: round(v, 4) for k, v in scores.items()},
                    }
                )
                del ids_mx, logits, logp
                mx.clear_cache()

                done = idx + 1
                if done == 1 or done == total or (done % 25 == 0):
                    elapsed = time.perf_counter() - t0
                    tag = f"{progress_prefix} " if progress_prefix else ""
                    print(
                        f"    [arc] {tag}[{done}/{total}] running={correct}/{done} "
                        f"({100.0 * correct / done:.2f}%) elapsed={elapsed:.1f}s",
                        flush=True,
                    )

        return {
            "correct": correct,
            "total": total,
            "acc": round(correct / max(1, total), 6),
            "acc_pct": round(100.0 * correct / max(1, total), 2),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "records": records,
            "complete": True,
        }
    finally:
        if entered_hook and hook_ctx is not None:
            hook_ctx.__exit__(None, None, None)


# ---------------------------------------------------------------------------
# 10. Section Runners (Atomic Per-Arm Checkpointing + `--resume` Idempotency)
# ---------------------------------------------------------------------------
def _extract_ppl_map(ppl_dict: dict[str, Any], key: str = "ppl") -> dict[str, float]:
    return {dom: float(v[key]) for dom, v in ppl_dict.items() if isinstance(v, dict) and key in v}


def _arm_is_complete(
    sec_arms: dict[str, Any],
    arm_name: str,
    *,
    min_gsm8k_n: int | None = None,
    min_niah_total: int | None = None,
    min_arc_n: int | None = None,
) -> bool:
    arm = sec_arms.get(arm_name)
    if not isinstance(arm, dict) or arm.get("status") != "complete":
        return False
    if min_gsm8k_n is not None:
        g = arm.get("gsm8k")
        if not isinstance(g, dict) or int(g.get("total", 0)) < int(min_gsm8k_n):
            return False
    if min_niah_total is not None:
        ni = arm.get("niah")
        if not isinstance(ni, dict) or int(ni.get("total", 0)) < int(min_niah_total):
            return False
    if min_arc_n is not None:
        ar = arm.get("arc")
        if not isinstance(ar, dict) or int(ar.get("total", 0)) < int(min_arc_n):
            return False
    return True


def _compute_sweep_spearman(
    census_layers: dict[str, Any],
    skip_ppl_by_layer: dict[str, Any],
    baseline_ppl: dict[str, float],
    *,
    layer_ids: Sequence[int],
    metric_keys: Sequence[str],
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """
    Compute Spearman rho + permutation p between per-layer causal skip damage
    (`mean_delta_ppl` across 3 domains, `english_delta_ppl`, `math_delta_ppl`, `python_delta_ppl`)
    and each passive predictor in `metric_keys`.
    """
    valid_ids = [
        l for l in layer_ids if str(l) in census_layers and str(l) in skip_ppl_by_layer
    ]
    if len(valid_ids) < 2:
        return {"n_layers": len(valid_ids), "correlations": {}}

    targets: dict[str, list[float]] = {
        "mean_delta_ppl": [],
        "english_delta_ppl": [],
        "math_delta_ppl": [],
        "python_delta_ppl": [],
    }
    for l in valid_ids:
        ppl_l = skip_ppl_by_layer[str(l)]
        de = float(ppl_l["english"]["ppl"]) - float(baseline_ppl["english"])
        dm = float(ppl_l["math"]["ppl"]) - float(baseline_ppl["math"])
        dp = float(ppl_l["python"]["ppl"]) - float(baseline_ppl["python"])
        targets["english_delta_ppl"].append(de)
        targets["math_delta_ppl"].append(dm)
        targets["python_delta_ppl"].append(dp)
        targets["mean_delta_ppl"].append((de + dm + dp) / 3.0)

    corrs: dict[str, dict[str, Any]] = {}
    for m_key in metric_keys:
        xs = [float(census_layers[str(l)][m_key]) for l in valid_ids if m_key in census_layers[str(l)]]
        if len(xs) != len(valid_ids):
            continue
        corrs[m_key] = {}
        for t_key, ys in targets.items():
            corrs[m_key][t_key] = spearman_rank_corr(xs, ys, n_perm=10000, seed=seed)

    return {"n_layers": len(valid_ids), "layer_ids": list(valid_ids), "correlations": corrs}


def _normalize_only_arms(only_arms: str | Collection[str] | None) -> set[str] | None:
    if only_arms is None:
        return None
    if isinstance(only_arms, str):
        items = [a.strip() for a in only_arms.split(",") if a.strip()]
    else:
        items = [str(a).strip() for a in only_arms if str(a).strip()]
    return set(items) if items else None


def _arm_selected(arm_name: str, arm_filter: set[str] | None) -> bool:
    return arm_filter is None or arm_name in arm_filter


def _baseline_selected(arm_filter: set[str] | None) -> bool:
    return arm_filter is None or bool(arm_filter & BASELINE_ARM_ALIASES)


def _arm_selected_or_baseline(arm_name: str, arm_filter: set[str] | None) -> bool:
    if arm_name == "baseline":
        return _baseline_selected(arm_filter)
    return _arm_selected(arm_name, arm_filter)


def _any_qwen35_arm_selected(arm_filter: set[str] | None) -> bool:
    if arm_filter is None:
        return True
    static_set = set(QWEN35_STATIC_ARM_NAMES)
    return any((a in static_set) or bool(_QWEN35_DYNAMIC_ARM_RE.match(a)) for a in arm_filter)


def _has_complete_ppl(
    arm_dict: dict[str, Any] | None,
    domains: Sequence[str] = ("english", "math", "python"),
) -> bool:
    if not isinstance(arm_dict, dict):
        return False
    ppl = arm_dict.get("ppl")
    if not isinstance(ppl, dict) or not ppl:
        return False
    return all(isinstance(ppl.get(d), dict) and "ppl" in ppl[d] for d in domains)


def _has_complete_arc(arm_dict: dict[str, Any] | None, min_arc_n: int) -> bool:
    if min_arc_n <= 0 or not isinstance(arm_dict, dict):
        return False
    ar = arm_dict.get("arc")
    return (
        isinstance(ar, dict)
        and int(ar.get("total", 0)) >= int(min_arc_n)
        and bool(ar.get("complete", True))
    )


def _has_complete_gsm8k(arm_dict: dict[str, Any] | None, min_gsm8k_n: int) -> bool:
    if min_gsm8k_n <= 0 or not isinstance(arm_dict, dict):
        return False
    g = arm_dict.get("gsm8k")
    return (
        isinstance(g, dict)
        and int(g.get("total", 0)) >= int(min_gsm8k_n)
        and bool(g.get("complete", True))
    )


def _validate_only_arms_for_sections(
    arm_filter: set[str] | None,
    sections: Sequence[str],
) -> None:
    if arm_filter is None:
        return
    has_qwen4 = any(s in QWEN4_SECTIONS for s in sections)
    has_qwen35 = "qwen35" in sections
    valid: set[str] = set(BASELINE_ARM_ALIASES) if has_qwen4 else set()
    for sec in sections:
        if sec == "qwen35":
            valid.update(QWEN35_STATIC_ARM_NAMES)
        else:
            valid.update(QWEN4_SECTION_ARM_NAMES.get(sec, ()))
    unknown = sorted(
        a
        for a in arm_filter
        if a not in valid and not (has_qwen35 and _QWEN35_DYNAMIC_ARM_RE.match(a))
    )
    if unknown:
        hint = (
            " (plus dynamic Qwen3.5 skip_(attn|dn)_(quiet|open)_<k>_L<idx>)"
            if has_qwen35
            else ""
        )
        raise ValueError(
            f"Unknown --only-arms {unknown!r} for sections {list(sections)!r}; "
            f"valid choices: {sorted(valid)}{hint}"
        )


def _ensure_qwen4_baseline(
    model: nn.Module,
    tokenizer: Any,
    chunks_by_domain: dict[str, list[list[int]]],
    payload: dict[str, Any],
    save_fn: Callable[[], None],
    *,
    ple_cache: PrefillPLECache | None,
    gsm8k_n: int,
    gsm8k_max_tokens: int,
    need_gsm8k: bool,
    check_baseline_floor: bool,
    gsm8k_problems: Sequence[dict[str, Any]] | None = None,
    checkpoint_every: int = 50,
) -> dict[str, Any]:
    """Ensure shared Qwen4 baseline PPL (and optionally GSM8K) is computed once & cached."""
    base = payload.setdefault("qwen4_baseline", {})
    changed = False
    expected_doms = tuple(d for d in ("english", "math", "python") if d in chunks_by_domain)
    if not _has_complete_ppl(base, expected_doms):
        print("\n=== [Qwen4 Baseline] 3-Domain PPL Parity Check ===", flush=True)
        pass1_ref = {d: PASS1_BASELINES[d]["ppl"] for d in ("english", "math", "python")}
        base["ppl"] = eval_domains_ppl_with_pos2(
            model,
            chunks_by_domain,
            baseline_ref=pass1_ref,
            ple_cache=ple_cache,
        )
        changed = True
    if need_gsm8k and not _has_complete_gsm8k(base, gsm8k_n):
        prev_gsm = base.get("gsm8k") if isinstance(base.get("gsm8k"), dict) else {}
        existing = prev_gsm.get("records")
        prior_elapsed = float(prev_gsm.get("elapsed_sec", 0.0))

        def _on_base_ckpt(partial_gsm: dict[str, Any]) -> None:
            base["status"] = "in_progress"
            base["gsm8k"] = partial_gsm
            save_fn()

        print(f"\n=== [Qwen4 Baseline] Greedy GSM8K (N={gsm8k_n}) ===", flush=True)
        base["gsm8k"] = eval_gsm8k_p3(
            model,
            tokenizer,
            n=gsm8k_n,
            max_tokens=gsm8k_max_tokens,
            check_baseline_floor=check_baseline_floor,
            problems=gsm8k_problems,
            existing_records=existing,
            prior_elapsed_sec=prior_elapsed,
            progress_prefix="q4_baseline",
            on_checkpoint=_on_base_ckpt,
            checkpoint_every=checkpoint_every,
        )
        base["status"] = "complete"
        changed = True
    if changed:
        save_fn()
    return base


def run_qwen4_c1_section(
    model: nn.Module,
    tokenizer: Any,
    chunks_by_domain: dict[str, list[list[int]]],
    payload: dict[str, Any],
    save_fn: Callable[[], None],
    *,
    ple_cache: PrefillPLECache | None = None,
    gsm8k_n: int = 200,
    gsm8k_max_tokens: int = 384,
    include_full_ppl_sweep: bool = True,
    seed: int = DEFAULT_SEED,
    check_baseline_floor: bool = True,
    only_arms: str | Collection[str] | None = None,
    gsm8k_problems: Sequence[dict[str, Any]] | None = None,
    checkpoint_every: int = 50,
) -> dict[str, Any]:
    """Claim 1: Layer-Level Gate Inversion + Full-Stack Spearman Sweep + L31 Sniper Proof."""
    print("\n================ [SECTION: qwen4_c1] ================", flush=True)
    t0 = time.perf_counter()
    arm_filter = _normalize_only_arms(only_arms)

    c1_specs: list[tuple[str, dict[str, Any]]] = [
        ("skip_qsa_L31", {"skip_qsa_layers": [31]}),
        ("skip_qsa_L19", {"skip_qsa_layers": [19]}),
        ("skip_qsa_L35", {"skip_qsa_layers": [35]}),
        ("skip_qsa_L27", {"skip_qsa_layers": [27]}),
        ("skip_qsa_L39", {"skip_qsa_layers": [39]}),
        ("skip_dn_L37", {"skip_deltanet_layers": [37]}),
        ("skip_dn_L36", {"skip_deltanet_layers": [36]}),
        ("qsa_L31_drop_lt_01", {"qsa_gate_threshold": 0.1, "qsa_gate_layers": [31]}),
        ("qsa_L31_drop_top5pct", {"qsa_drop_top_frac": 0.05, "qsa_gate_layers": [31]}),
        ("qsa_L31_drop_rand5pct", {"qsa_drop_rand_frac": 0.05, "qsa_gate_layers": [31], "seed": seed}),
    ]
    selected_c1 = [arm_name for arm_name, _ in c1_specs if _arm_selected(arm_name, arm_filter)]
    need_base_gsm8k = _baseline_selected(arm_filter) or bool(selected_c1)
    if arm_filter is not None and not need_base_gsm8k:
        print("  [qwen4_c1] Skipping section (0 matching --only-arms)", flush=True)
        return payload.get("sections", {}).get("qwen4_c1", {})

    base = _ensure_qwen4_baseline(
        model,
        tokenizer,
        chunks_by_domain,
        payload,
        save_fn,
        ple_cache=ple_cache,
        gsm8k_n=gsm8k_n,
        gsm8k_max_tokens=gsm8k_max_tokens,
        need_gsm8k=need_base_gsm8k,
        check_baseline_floor=check_baseline_floor,
        gsm8k_problems=gsm8k_problems,
        checkpoint_every=checkpoint_every,
    )
    base_ppl_map = _extract_ppl_map(base["ppl"])
    base_pos2_map = _extract_ppl_map(base["ppl"], "pos_ge_2_ppl")

    sec = payload.setdefault("sections", {}).setdefault("qwen4_c1", {})
    prior_sec_elapsed = float(sec.get("elapsed_sec", 0.0))
    arms = sec.setdefault("arms", {})

    # 1. Full-stack passive gate census + all-QSA & all-non-L0-DeltaNet PPL skip sweep
    if include_full_ppl_sweep and arm_filter is None:
        sweep = sec.setdefault("full_stack_ppl_sweep", {})
        if "passive_census" not in sweep:
            print("  [c1_sweep] Running passive full-stack gate census + ShortGPT BI...", flush=True)
            with P3HookContext(model, {"passive_gate_census": True}) as hctx:
                _ = eval_domains_ppl_with_pos2(
                    model, chunks_by_domain, hook_ctx=hctx, ple_cache=ple_cache, verbose=False
                )
                sweep["passive_census"] = hctx.summarize_passive_census()
            save_fn()

        qsa_skips = sweep.setdefault("skip_qsa_all_ppl", {})
        dn_skips = sweep.setdefault("skip_dn_non_l0_ppl", {})
        layers = getattr(model, "model", model).layers
        qsa_ids = [i for i, l in enumerate(layers) if getattr(l, "layer_type", None) == "full_attention"]
        dn_ids = [
            i for i, l in enumerate(layers) if getattr(l, "layer_type", None) == "linear_attention" and i > 0
        ]

        for l_idx in qsa_ids:
            if str(l_idx) in qsa_skips:
                continue
            print(f"  [c1_sweep] Skip QSA L{l_idx} (3-domain PPL)...", flush=True)
            with P3HookContext(model, {"skip_qsa_layers": [l_idx]}) as hctx:
                qsa_skips[str(l_idx)] = eval_domains_ppl_with_pos2(
                    model,
                    chunks_by_domain,
                    hook_ctx=hctx,
                    baseline_ref=base_ppl_map,
                    baseline_pos2_ref=base_pos2_map,
                    ple_cache=ple_cache,
                )
            save_fn()

        for l_idx in dn_ids:
            if str(l_idx) in dn_skips:
                continue
            print(f"  [c1_sweep] Skip DeltaNet L{l_idx} (3-domain PPL)...", flush=True)
            with P3HookContext(model, {"skip_deltanet_layers": [l_idx]}) as hctx:
                dn_skips[str(l_idx)] = eval_domains_ppl_with_pos2(
                    model,
                    chunks_by_domain,
                    hook_ctx=hctx,
                    baseline_ref=base_ppl_map,
                    baseline_pos2_ref=base_pos2_map,
                    ple_cache=ple_cache,
                )
            save_fn()

        metric_keys = (
            "gate_mean",
            "frac_lt_01",
            "block_influence",
            "attn_delta_ratio",
            "p99_over_mean",
            "std_over_mean",
            "gini",
        )
        sweep["spearman_qsa"] = _compute_sweep_spearman(
            sweep["passive_census"], qsa_skips, base_ppl_map, layer_ids=qsa_ids, metric_keys=metric_keys, seed=seed
        )
        sweep["spearman_deltanet"] = _compute_sweep_spearman(
            sweep["passive_census"], dn_skips, base_ppl_map, layer_ids=dn_ids, metric_keys=metric_keys, seed=seed
        )
        save_fn()

    # 2. Core GSM8K + 3-domain PPL arms (including L27, L39, and L31 sniper proof!)
    if arm_filter is None or _baseline_selected(arm_filter) or "baseline" not in arms:
        arms["baseline"] = {
            "status": "complete",
            "config": {},
            "ppl": base["ppl"],
            "gsm8k": base["gsm8k"],
        }
        save_fn()

    expected_doms = tuple(d for d in ("english", "math", "python") if d in chunks_by_domain)
    for arm_name, hook_cfg in c1_specs:
        if not _arm_selected(arm_name, arm_filter):
            print(f"  [qwen4_c1] Skipping arm {arm_name} (not in --only-arms)", flush=True)
            continue
        if _arm_is_complete(arms, arm_name, min_gsm8k_n=gsm8k_n):
            print(f"  [qwen4_c1] Skipping completed arm {arm_name} (--resume)", flush=True)
            continue
        print(f"\n  [qwen4_c1] Running arm: {arm_name} ({hook_cfg})", flush=True)
        prev_arm = copy.deepcopy(arms[arm_name]) if isinstance(arms.get(arm_name), dict) else {}
        prev_gsm = prev_arm.get("gsm8k") if isinstance(prev_arm.get("gsm8k"), dict) else {}
        existing_rec = prev_gsm.get("records")
        prior_gsm_elapsed = float(prev_gsm.get("elapsed_sec", 0.0))
        prev_gsm_tel_snap = copy.deepcopy(prev_arm.get("mask_telemetry_gsm8k") or {})
        if (
            prev_arm.get("status") == "complete"
            and int(prev_gsm.get("total", 0)) == 200
            and gsm8k_n > 200
            and "mask_telemetry_gsm8k_n200" not in prev_arm
            and prev_gsm_tel_snap
        ):
            prev_arm["mask_telemetry_gsm8k_n200"] = copy.deepcopy(prev_gsm_tel_snap)
        has_prev_ppl = _has_complete_ppl(prev_arm, expected_doms)

        with P3HookContext(model, hook_cfg) as hctx:
            if has_prev_ppl:
                ppl_res = prev_arm["ppl"]
                ppl_mask_tel = copy.deepcopy(prev_arm.get("mask_telemetry_ppl") or {})
            else:
                ppl_res = eval_domains_ppl_with_pos2(
                    model,
                    chunks_by_domain,
                    hook_ctx=hctx,
                    baseline_ref=base_ppl_map,
                    baseline_pos2_ref=base_pos2_map,
                    ple_cache=ple_cache,
                )
                ppl_mask_tel = hctx.get_mask_telemetry()
                hctx.reset_telemetry()

            def _on_c1_ckpt(partial_gsm: dict[str, Any]) -> None:
                merged_tel = _merge_mask_telemetry(prev_gsm_tel_snap, hctx.get_mask_telemetry())
                arm_ckpt = copy.deepcopy(prev_arm)
                arm_ckpt.update(
                    {
                        "status": "in_progress",
                        "config": hook_cfg,
                        "ppl": ppl_res,
                        "gsm8k": partial_gsm,
                        "mask_telemetry_ppl": ppl_mask_tel,
                        "mask_telemetry_gsm8k": merged_tel,
                    }
                )
                arms[arm_name] = arm_ckpt
                save_fn()

            gsm_res = eval_gsm8k_p3(
                model,
                tokenizer,
                n=gsm8k_n,
                max_tokens=gsm8k_max_tokens,
                hook_ctx=hctx,
                problems=gsm8k_problems,
                existing_records=existing_rec,
                prior_elapsed_sec=prior_gsm_elapsed,
                progress_prefix=arm_name,
                on_checkpoint=_on_c1_ckpt,
                checkpoint_every=checkpoint_every,
            )
            gsm_mask_tel = _merge_mask_telemetry(prev_gsm_tel_snap, hctx.get_mask_telemetry())
        arm_done = copy.deepcopy(prev_arm)
        arm_done.update(
            {
                "status": "complete",
                "config": hook_cfg,
                "ppl": ppl_res,
                "gsm8k": gsm_res,
                "mask_telemetry_ppl": ppl_mask_tel,
                "mask_telemetry_gsm8k": gsm_mask_tel,
                "vs_baseline": paired_eval_stats(base["gsm8k"]["records"], gsm_res["records"], seed=seed),
            }
        )
        arms[arm_name] = arm_done
        save_fn()

    # Head-to-head paired comparisons
    h2h_pairs = [
        ("skip_qsa_L31_vs_skip_qsa_L19", "skip_qsa_L19", "skip_qsa_L31"),
        ("skip_qsa_L31_vs_skip_qsa_L35", "skip_qsa_L35", "skip_qsa_L31"),
        ("skip_qsa_L31_vs_skip_qsa_L27", "skip_qsa_L27", "skip_qsa_L31"),
        ("skip_dn_L37_vs_skip_dn_L36", "skip_dn_L36", "skip_dn_L37"),
        ("qsa_L31_drop_top5pct_vs_qsa_L31_drop_lt_01", "qsa_L31_drop_lt_01", "qsa_L31_drop_top5pct"),
        ("qsa_L31_drop_top5pct_vs_qsa_L31_drop_rand5pct", "qsa_L31_drop_rand5pct", "qsa_L31_drop_top5pct"),
    ]
    h2h: dict[str, Any] = {}
    for label, a_base, a_arm in h2h_pairs:
        if (
            a_base in arms
            and a_arm in arms
            and "gsm8k" in arms[a_base]
            and "gsm8k" in arms[a_arm]
        ):
            h2h[label] = paired_eval_stats(
                arms[a_base]["gsm8k"]["records"], arms[a_arm]["gsm8k"]["records"], seed=seed
            )
    sec["head_to_head"] = h2h
    sec["elapsed_sec"] = round(prior_sec_elapsed + (time.perf_counter() - t0), 2)
    save_fn()
    return sec


def run_qwen4_c2_section(
    model: nn.Module,
    tokenizer: Any,
    chunks_by_domain: dict[str, list[list[int]]],
    payload: dict[str, Any],
    save_fn: Callable[[], None],
    *,
    ple_cache: PrefillPLECache | None = None,
    gsm8k_n: int = 200,
    gsm8k_max_tokens: int = 384,
    seed: int = DEFAULT_SEED,
    check_baseline_floor: bool = True,
    only_arms: str | Collection[str] | None = None,
    gsm8k_problems: Sequence[dict[str, Any]] | None = None,
    checkpoint_every: int = 50,
) -> dict[str, Any]:
    """Claim 2: <0.1 Channel Denoising vs Exact Matched-Sparsity Random & Pre-Gate Magnitude + 5-Pt Sweep."""
    print("\n================ [SECTION: qwen4_c2] ================", flush=True)
    t0 = time.perf_counter()
    arm_filter = _normalize_only_arms(only_arms)

    c2_specs: list[tuple[str, dict[str, Any]]] = [
        ("dn_z_lt_01", {"deltanet_z_threshold": 0.1}),
        ("dn_rand_matched", {"deltanet_rand_matched_thresh": 0.1, "seed": seed}),
        ("dn_pregate_mag_matched", {"deltanet_pregate_mag_matched_thresh": 0.1}),
        ("qsa_gate_lt_01", {"qsa_gate_threshold": 0.1}),
        ("qsa_rand_matched", {"qsa_rand_matched_thresh": 0.1, "seed": seed}),
        ("qsa_pregate_mag_matched", {"qsa_pregate_mag_matched_thresh": 0.1}),
    ]
    selected_c2 = [arm_name for arm_name, _ in c2_specs if _arm_selected(arm_name, arm_filter)]
    need_base_gsm8k = _baseline_selected(arm_filter) or bool(selected_c2)
    if arm_filter is not None and not need_base_gsm8k:
        print("  [qwen4_c2] Skipping section (0 matching --only-arms)", flush=True)
        return payload.get("sections", {}).get("qwen4_c2", {})

    base = _ensure_qwen4_baseline(
        model,
        tokenizer,
        chunks_by_domain,
        payload,
        save_fn,
        ple_cache=ple_cache,
        gsm8k_n=gsm8k_n,
        gsm8k_max_tokens=gsm8k_max_tokens,
        need_gsm8k=need_base_gsm8k,
        check_baseline_floor=check_baseline_floor,
        gsm8k_problems=gsm8k_problems,
        checkpoint_every=checkpoint_every,
    )
    base_ppl_map = _extract_ppl_map(base["ppl"])
    base_pos2_map = _extract_ppl_map(base["ppl"], "pos_ge_2_ppl")

    sec = payload.setdefault("sections", {}).setdefault("qwen4_c2", {})
    prior_sec_elapsed = float(sec.get("elapsed_sec", 0.0))
    arms = sec.setdefault("arms", {})

    # 1. Fast 5-point PPL threshold sweep `{0.05, 0.1, 0.2, 0.3, 0.5}`
    if arm_filter is None:
        sweep = sec.setdefault("threshold_ppl_sweep", {})
        for family, cfg_key in (("deltanet", "deltanet_z_threshold"), ("qsa", "qsa_gate_threshold")):
            fam_store = sweep.setdefault(family, {})
            for thr in DEFAULT_THRESH_SWEEP:
                t_key = str(thr)
                if t_key in fam_store:
                    continue
                print(f"  [c2_sweep] {family} thresh={thr} (3-domain PPL)...", flush=True)
                with P3HookContext(model, {cfg_key: thr}) as hctx:
                    ppl_t = eval_domains_ppl_with_pos2(
                        model,
                        chunks_by_domain,
                        hook_ctx=hctx,
                        baseline_ref=base_ppl_map,
                        baseline_pos2_ref=base_pos2_map,
                        ple_cache=ple_cache,
                    )
                    tel_t = hctx.get_mask_telemetry()
                fam_store[t_key] = {"threshold": thr, "ppl": ppl_t, "mask_telemetry": tel_t}
                save_fn()

    # 2. Core Claim 2 arms (N=200 GSM8K + 3-domain PPL + exact parity telemetry)
    expected_doms = tuple(d for d in ("english", "math", "python") if d in chunks_by_domain)
    for arm_name, hook_cfg in c2_specs:
        if not _arm_selected(arm_name, arm_filter):
            print(f"  [qwen4_c2] Skipping arm {arm_name} (not in --only-arms)", flush=True)
            continue
        if _arm_is_complete(arms, arm_name, min_gsm8k_n=gsm8k_n):
            print(f"  [qwen4_c2] Skipping completed arm {arm_name} (--resume)", flush=True)
            continue
        print(f"\n  [qwen4_c2] Running arm: {arm_name} ({hook_cfg})", flush=True)
        prev_arm = copy.deepcopy(arms[arm_name]) if isinstance(arms.get(arm_name), dict) else {}
        prev_gsm = prev_arm.get("gsm8k") if isinstance(prev_arm.get("gsm8k"), dict) else {}
        existing_rec = prev_gsm.get("records")
        prior_gsm_elapsed = float(prev_gsm.get("elapsed_sec", 0.0))
        prev_gsm_tel_snap = copy.deepcopy(prev_arm.get("mask_telemetry_gsm8k") or {})
        if (
            prev_arm.get("status") == "complete"
            and int(prev_gsm.get("total", 0)) == 200
            and gsm8k_n > 200
            and "mask_telemetry_gsm8k_n200" not in prev_arm
            and prev_gsm_tel_snap
        ):
            prev_arm["mask_telemetry_gsm8k_n200"] = copy.deepcopy(prev_gsm_tel_snap)
        has_prev_ppl = _has_complete_ppl(prev_arm, expected_doms)

        with P3HookContext(model, hook_cfg) as hctx:
            if has_prev_ppl:
                ppl_res = prev_arm["ppl"]
                ppl_tel = copy.deepcopy(prev_arm.get("mask_telemetry_ppl") or {})
            else:
                ppl_res = eval_domains_ppl_with_pos2(
                    model,
                    chunks_by_domain,
                    hook_ctx=hctx,
                    baseline_ref=base_ppl_map,
                    baseline_pos2_ref=base_pos2_map,
                    ple_cache=ple_cache,
                )
                ppl_tel = hctx.get_mask_telemetry()
                hctx.reset_telemetry()

            def _on_c2_ckpt(partial_gsm: dict[str, Any]) -> None:
                merged_tel = _merge_mask_telemetry(prev_gsm_tel_snap, hctx.get_mask_telemetry())
                arm_ckpt = copy.deepcopy(prev_arm)
                arm_ckpt.update(
                    {
                        "status": "in_progress",
                        "config": hook_cfg,
                        "ppl": ppl_res,
                        "gsm8k": partial_gsm,
                        "mask_telemetry_ppl": ppl_tel,
                        "mask_telemetry_gsm8k": merged_tel,
                    }
                )
                arms[arm_name] = arm_ckpt
                save_fn()

            gsm_res = eval_gsm8k_p3(
                model,
                tokenizer,
                n=gsm8k_n,
                max_tokens=gsm8k_max_tokens,
                hook_ctx=hctx,
                problems=gsm8k_problems,
                existing_records=existing_rec,
                prior_elapsed_sec=prior_gsm_elapsed,
                progress_prefix=arm_name,
                on_checkpoint=_on_c2_ckpt,
                checkpoint_every=checkpoint_every,
            )
            gsm_tel = _merge_mask_telemetry(prev_gsm_tel_snap, hctx.get_mask_telemetry())
        arm_done = copy.deepcopy(prev_arm)
        arm_done.update(
            {
                "status": "complete",
                "config": hook_cfg,
                "ppl": ppl_res,
                "gsm8k": gsm_res,
                "mask_telemetry_ppl": ppl_tel,
                "mask_telemetry_gsm8k": gsm_tel,
                "vs_baseline": paired_eval_stats(base["gsm8k"]["records"], gsm_res["records"], seed=seed),
            }
        )
        arms[arm_name] = arm_done
        save_fn()

    h2h_pairs = [
        ("dn_z_lt_01_vs_dn_rand_matched", "dn_rand_matched", "dn_z_lt_01"),
        ("dn_z_lt_01_vs_dn_pregate_mag_matched", "dn_pregate_mag_matched", "dn_z_lt_01"),
        ("qsa_gate_lt_01_vs_qsa_rand_matched", "qsa_rand_matched", "qsa_gate_lt_01"),
        ("qsa_gate_lt_01_vs_qsa_pregate_mag_matched", "qsa_pregate_mag_matched", "qsa_gate_lt_01"),
    ]
    h2h: dict[str, Any] = {}
    for label, a_base, a_arm in h2h_pairs:
        if (
            a_base in arms
            and a_arm in arms
            and "gsm8k" in arms[a_base]
            and "gsm8k" in arms[a_arm]
        ):
            h2h[label] = paired_eval_stats(
                arms[a_base]["gsm8k"]["records"], arms[a_arm]["gsm8k"]["records"], seed=seed
            )
    sec["head_to_head"] = h2h
    sec["elapsed_sec"] = round(prior_sec_elapsed + (time.perf_counter() - t0), 2)
    save_fn()
    return sec


def run_qwen4_c3a_section(
    model: nn.Module,
    tokenizer: Any,
    chunks_by_domain: dict[str, list[list[int]]],
    payload: dict[str, Any],
    save_fn: Callable[[], None],
    *,
    ple_cache: PrefillPLECache | None = None,
    gsm8k_n: int = 200,
    gsm8k_max_tokens: int = 384,
    seed: int = DEFAULT_SEED,
    check_baseline_floor: bool = True,
    only_arms: str | Collection[str] | None = None,
    gsm8k_problems: Sequence[dict[str, Any]] | None = None,
    checkpoint_every: int = 50,
) -> dict[str, Any]:
    """
    Claim 3a: Normalization-Induced Gate Inversion in Layer-1 PLE:
      - `no_ple`
      - `ple_4kb_mean` (4 KB empirical Eng chunk 0 mean)
      - `ple_4kb_table_mean` (4 KB strictly data-free uniform table mean, 0 text leakage)
      - `ple_4kb_rand_norm_matched` (4 KB exact RMS-matched random control)
      - `ple_gate_respecting_norm` (direct algebraic-theorem control: `gate_sig * norm_conv(value)`)
      - `shuffled_ngram_emb`
    Logs `gate_sig_mean`, `gated_norm`, `conv_norm`, `cos_offdiag` on EVERY arm.
    """
    print("\n================ [SECTION: qwen4_c3a] ================", flush=True)
    t0 = time.perf_counter()
    arm_filter = _normalize_only_arms(only_arms)

    c3a_arm_names = QWEN4_SECTION_ARM_NAMES["qwen4_c3a"]
    selected_c3a = [n for n in c3a_arm_names if _arm_selected(n, arm_filter)]
    need_base_gsm8k = _baseline_selected(arm_filter) or bool(selected_c3a)
    if arm_filter is not None and not need_base_gsm8k:
        print("  [qwen4_c3a] Skipping section (0 matching --only-arms)", flush=True)
        return payload.get("sections", {}).get("qwen4_c3a", {})

    base = _ensure_qwen4_baseline(
        model,
        tokenizer,
        chunks_by_domain,
        payload,
        save_fn,
        ple_cache=ple_cache,
        gsm8k_n=gsm8k_n,
        gsm8k_max_tokens=gsm8k_max_tokens,
        need_gsm8k=need_base_gsm8k,
        check_baseline_floor=check_baseline_floor,
        gsm8k_problems=gsm8k_problems,
        checkpoint_every=checkpoint_every,
    )
    base_ppl_map = _extract_ppl_map(base["ppl"])
    base_pos2_map = _extract_ppl_map(base["ppl"], "pos_ge_2_ppl")

    sec = payload.setdefault("sections", {}).setdefault("qwen4_c3a", {})
    prior_sec_elapsed = float(sec.get("elapsed_sec", 0.0))
    arms = sec.setdefault("arms", {})

    need_diag = "ple_mean_diagnostics" not in sec
    need_emp = need_diag or any(
        _arm_selected(n, arm_filter) and not _arm_is_complete(arms, n, min_gsm8k_n=gsm8k_n)
        for n in ("ple_4kb_mean", "ple_4kb_rand_norm_matched")
    )
    need_df = need_diag or (
        _arm_selected("ple_4kb_table_mean", arm_filter)
        and not _arm_is_complete(arms, "ple_4kb_table_mean", min_gsm8k_n=gsm8k_n)
    )

    emp_info = (
        compute_empirical_ple_mean(model, chunks_by_domain["english"][0], ple_cache=ple_cache)
        if need_emp
        else None
    )
    df_info = (
        compute_data_free_ple_table_mean(model, n_samples_per_head=4096, seed=seed)
        if need_df
        else None
    )
    if emp_info is not None and df_info is not None:
        cos_emp_df = vector_cosine(emp_info["mean_vec"], df_info["mean_vec"])
        sec["ple_mean_diagnostics"] = {
            "embed_dim": emp_info["embed_dim"],
            "table_bytes": emp_info["table_bytes"],
            "empirical_eng0_emb_rms": round(emp_info["emp_emb_rms"], 6),
            "empirical_eng0_mean_vec_rms": round(emp_info["mean_vec_rms"], 6),
            "data_free_table_mean_rms": round(df_info["mean_vec_rms"], 6),
            "data_free_samples_per_head": df_info["n_samples_per_head"],
            "cosine_table_mean_vs_eng0_mean": round(cos_emp_df, 6),
        }
        print(
            f"  [qwen4_c3a] emp_eng0_mean_rms={emp_info['mean_vec_rms']:.6f}, "
            f"data_free_table_mean_rms={df_info['mean_vec_rms']:.6f}, "
            f"cos(table_mean, eng0_mean)={cos_emp_df:.6f}",
            flush=True,
        )

    # NOTE: NEVER pass `ple_cache` when `ple_embedding` is replaced or disabled!
    c3a_specs: list[tuple[str, dict[str, Any] | None, bool]] = [
        ("no_ple", {"ple_mode": "no_ple"}, False),
        (
            "ple_4kb_mean",
            (
                {"ple_zero_table_mode": "ple_4kb_mean", "ple_mean_vec": emp_info["mean_vec"]}
                if emp_info is not None
                else None
            ),
            False,
        ),
        (
            "ple_4kb_table_mean",
            (
                {"ple_zero_table_mode": "ple_4kb_table_mean", "ple_mean_vec": df_info["mean_vec"]}
                if df_info is not None
                else None
            ),
            False,
        ),
        (
            "ple_4kb_rand_norm_matched",
            (
                {
                    "ple_zero_table_mode": "ple_4kb_rand_norm_matched",
                    "ple_target_rms": emp_info["mean_vec_rms"],
                    "ple_embed_dim": emp_info["embed_dim"],
                    "ple_seed": seed,
                }
                if emp_info is not None
                else None
            ),
            False,
        ),
        ("ple_gate_respecting_norm", {"ple_mode": "ple_gate_respecting_norm"}, True),
        ("shuffled_ngram_emb", {"ple_mode": "shuffled_ngram_emb"}, True),
    ]

    expected_doms = tuple(d for d in ("english", "math", "python") if d in chunks_by_domain)
    for arm_name, base_cfg, allow_ple_cache in c3a_specs:
        if not _arm_selected(arm_name, arm_filter):
            print(f"  [qwen4_c3a] Skipping arm {arm_name} (not in --only-arms)", flush=True)
            continue
        if _arm_is_complete(arms, arm_name, min_gsm8k_n=gsm8k_n):
            print(f"  [qwen4_c3a] Skipping completed arm {arm_name} (--resume)", flush=True)
            continue
        assert base_cfg is not None
        print(f"\n  [qwen4_c3a] Running arm: {arm_name}", flush=True)
        prev_arm = copy.deepcopy(arms[arm_name]) if isinstance(arms.get(arm_name), dict) else {}
        prev_gsm = prev_arm.get("gsm8k") if isinstance(prev_arm.get("gsm8k"), dict) else {}
        existing_rec = prev_gsm.get("records")
        prior_gsm_elapsed = float(prev_gsm.get("elapsed_sec", 0.0))
        has_prev_ppl = (
            _has_complete_ppl(prev_arm, expected_doms)
            and isinstance(prev_arm.get("post_ple_telemetry"), dict)
            and bool(prev_arm["post_ple_telemetry"])
        )

        # 1. PPL pass WITH ple_capture=True (skip if already present on resumed/extended arm)
        if has_prev_ppl:
            ppl_res = prev_arm["ppl"]
            ple_tel = copy.deepcopy(prev_arm["post_ple_telemetry"])
            tbl_bytes = prev_arm.get("table_bytes")
            actual_rms = prev_arm.get("actual_vec_rms")
        else:
            ppl_cfg = dict(base_cfg)
            ppl_cfg["ple_capture"] = True
            with P3HookContext(model, ppl_cfg) as hctx_ppl:
                ppl_res = eval_domains_ppl_with_pos2(
                    model,
                    chunks_by_domain,
                    hook_ctx=hctx_ppl,
                    baseline_ref=base_ppl_map,
                    baseline_pos2_ref=base_pos2_map,
                    ple_cache=(ple_cache if allow_ple_cache else None),
                )
                ple_tel = hctx_ppl.summarize_ple_telemetry()
                tbl_bytes = hctx_ppl.active_ple_table_bytes
                actual_rms = hctx_ppl.active_ple_actual_rms

        cfg_serializable = {
            k: v for k, v in base_cfg.items() if not isinstance(v, (mx.array, nn.Module))
        }
        actual_rms_out = round(float(actual_rms), 6) if actual_rms is not None else None

        # 2. GSM8K pass WITHOUT ple_capture eigvalsh overhead
        gsm_cfg = dict(base_cfg)
        gsm_cfg["ple_capture"] = False
        with P3HookContext(model, gsm_cfg) as hctx_gsm:
            def _on_c3a_ckpt(partial_gsm: dict[str, Any]) -> None:
                arm_ckpt = copy.deepcopy(prev_arm)
                arm_ckpt.update(
                    {
                        "status": "in_progress",
                        "config": cfg_serializable,
                        "table_bytes": tbl_bytes,
                        "actual_vec_rms": actual_rms_out,
                        "ppl": ppl_res,
                        "post_ple_telemetry": ple_tel,
                        "gsm8k": partial_gsm,
                    }
                )
                arms[arm_name] = arm_ckpt
                save_fn()

            gsm_res = eval_gsm8k_p3(
                model,
                tokenizer,
                n=gsm8k_n,
                max_tokens=gsm8k_max_tokens,
                hook_ctx=hctx_gsm,
                problems=gsm8k_problems,
                existing_records=existing_rec,
                prior_elapsed_sec=prior_gsm_elapsed,
                progress_prefix=arm_name,
                on_checkpoint=_on_c3a_ckpt,
                checkpoint_every=checkpoint_every,
            )

        arm_done = copy.deepcopy(prev_arm)
        arm_done.update(
            {
                "status": "complete",
                "config": cfg_serializable,
                "table_bytes": tbl_bytes,
                "actual_vec_rms": actual_rms_out,
                "ppl": ppl_res,
                "post_ple_telemetry": ple_tel,
                "gsm8k": gsm_res,
                "vs_baseline": paired_eval_stats(base["gsm8k"]["records"], gsm_res["records"], seed=seed),
            }
        )
        arms[arm_name] = arm_done
        save_fn()

    h2h_pairs = [
        ("ple_4kb_mean_vs_ple_4kb_rand_norm_matched", "ple_4kb_rand_norm_matched", "ple_4kb_mean"),
        ("ple_4kb_table_mean_vs_ple_4kb_rand_norm_matched", "ple_4kb_rand_norm_matched", "ple_4kb_table_mean"),
        ("ple_4kb_table_mean_vs_ple_4kb_mean", "ple_4kb_mean", "ple_4kb_table_mean"),
        ("ple_4kb_mean_vs_no_ple", "no_ple", "ple_4kb_mean"),
        ("ple_gate_respecting_norm_vs_no_ple", "no_ple", "ple_gate_respecting_norm"),
    ]
    h2h: dict[str, Any] = {}
    for label, a_base, a_arm in h2h_pairs:
        if (
            a_base in arms
            and a_arm in arms
            and "gsm8k" in arms[a_base]
            and "gsm8k" in arms[a_arm]
        ):
            h2h[label] = paired_eval_stats(
                arms[a_base]["gsm8k"]["records"], arms[a_arm]["gsm8k"]["records"], seed=seed
            )
    sec["head_to_head"] = h2h
    sec["elapsed_sec"] = round(prior_sec_elapsed + (time.perf_counter() - t0), 2)
    save_fn()
    return sec


def run_qwen4_c3b_section(
    model: nn.Module,
    tokenizer: Any,
    chunks_by_domain: dict[str, list[list[int]]],
    payload: dict[str, Any],
    save_fn: Callable[[], None],
    *,
    ple_cache: PrefillPLECache | None = None,
    run_gsm8k: bool = False,
    gsm8k_n: int = 200,
    gsm8k_max_tokens: int = 384,
    seed: int = DEFAULT_SEED,
    check_baseline_floor: bool = True,
    only_arms: str | Collection[str] | None = None,
    gsm8k_problems: Sequence[dict[str, Any]] | None = None,
    checkpoint_every: int = 50,
) -> dict[str, Any]:
    """Claim 3b: `pos=0/1` Boundary PLE Ablation + `L0..39` 4-Stream Spike Telemetry + `pos >= 2` PPL."""
    print("\n================ [SECTION: qwen4_c3b] ================", flush=True)
    t0 = time.perf_counter()
    arm_filter = _normalize_only_arms(only_arms)

    c3b_specs: list[tuple[str, dict[str, Any]]] = [
        ("baseline_spikes", {"capture_stream_spikes": True, "ple_capture": True}),
        (
            "ple_pos01_zero",
            {
                "ple_pos01_mode": "ple_pos01_zero",
                "capture_stream_spikes": True,
                "ple_capture": True,
            },
        ),
        (
            "ple_pos01_cap_gate",
            {
                "ple_pos01_mode": "ple_pos01_cap_gate",
                "ple_pos01_gate_cap": 0.05,
                "capture_stream_spikes": True,
                "ple_capture": True,
            },
        ),
    ]
    selected_c3b = [arm_name for arm_name, _ in c3b_specs if _arm_selected(arm_name, arm_filter)]
    if arm_filter is not None and not _baseline_selected(arm_filter) and not selected_c3b:
        print("  [qwen4_c3b] Skipping section (0 matching --only-arms)", flush=True)
        return payload.get("sections", {}).get("qwen4_c3b", {})

    need_base_gsm8k = _baseline_selected(arm_filter) or (
        run_gsm8k and any(arm_name != "baseline_spikes" for arm_name in selected_c3b)
    )
    base = _ensure_qwen4_baseline(
        model,
        tokenizer,
        chunks_by_domain,
        payload,
        save_fn,
        ple_cache=ple_cache,
        gsm8k_n=gsm8k_n,
        gsm8k_max_tokens=gsm8k_max_tokens,
        need_gsm8k=need_base_gsm8k,
        check_baseline_floor=check_baseline_floor,
        gsm8k_problems=gsm8k_problems,
        checkpoint_every=checkpoint_every,
    )
    base_ppl_map = _extract_ppl_map(base["ppl"])
    base_pos2_map = _extract_ppl_map(base["ppl"], "pos_ge_2_ppl")

    sec = payload.setdefault("sections", {}).setdefault("qwen4_c3b", {})
    prior_sec_elapsed = float(sec.get("elapsed_sec", 0.0))
    arms = sec.setdefault("arms", {})

    expected_doms = tuple(d for d in ("english", "math", "python") if d in chunks_by_domain)
    for arm_name, hook_cfg in c3b_specs:
        if not _arm_selected(arm_name, arm_filter):
            print(f"  [qwen4_c3b] Skipping arm {arm_name} (not in --only-arms)", flush=True)
            continue
        need_g = run_gsm8k and (arm_name != "baseline_spikes")
        if _arm_is_complete(arms, arm_name, min_gsm8k_n=(gsm8k_n if need_g else None)):
            print(f"  [qwen4_c3b] Skipping completed arm {arm_name} (--resume)", flush=True)
            continue
        print(f"\n  [qwen4_c3b] Running arm: {arm_name} ({hook_cfg})", flush=True)
        prev_arm = copy.deepcopy(arms[arm_name]) if isinstance(arms.get(arm_name), dict) else {}
        has_prev_ppl = (
            _has_complete_ppl(prev_arm, expected_doms)
            and isinstance(prev_arm.get("stream_spikes"), dict)
            and bool(prev_arm["stream_spikes"])
        )
        if has_prev_ppl:
            ppl_res = prev_arm["ppl"]
            spikes = copy.deepcopy(prev_arm["stream_spikes"])
            ple_tel = copy.deepcopy(prev_arm.get("post_ple_telemetry") or {})
            p01_tel = copy.deepcopy(prev_arm.get("pos01_telemetry") or {})
        else:
            with P3HookContext(model, hook_cfg) as hctx:
                ppl_res = eval_domains_ppl_with_pos2(
                    model,
                    chunks_by_domain,
                    hook_ctx=hctx,
                    baseline_ref=base_ppl_map,
                    baseline_pos2_ref=base_pos2_map,
                    ple_cache=ple_cache,
                )
                spikes = hctx.summarize_stream_spikes()
                ple_tel = hctx.summarize_ple_telemetry()
                p01_tel = hctx.summarize_pos01_telemetry()

        entry: dict[str, Any] = copy.deepcopy(prev_arm)
        entry.update(
            {
                "status": "complete",
                "config": hook_cfg,
                "ppl": ppl_res,
                "post_ple_telemetry": ple_tel,
                "pos01_telemetry": p01_tel,
                "stream_spikes": spikes,
            }
        )
        if need_g:
            gsm_cfg = {
                k: v
                for k, v in hook_cfg.items()
                if k not in ("capture_stream_spikes", "ple_capture")
            }
            prev_gsm = prev_arm.get("gsm8k") if isinstance(prev_arm.get("gsm8k"), dict) else {}
            existing_rec = prev_gsm.get("records")
            prior_gsm_elapsed = float(prev_gsm.get("elapsed_sec", 0.0))

            def _on_c3b_ckpt(partial_gsm: dict[str, Any]) -> None:
                arm_ckpt = copy.deepcopy(entry)
                arm_ckpt["status"] = "in_progress"
                arm_ckpt["gsm8k"] = partial_gsm
                arms[arm_name] = arm_ckpt
                save_fn()

            with P3HookContext(model, gsm_cfg) as hctx_g:
                gsm_res = eval_gsm8k_p3(
                    model,
                    tokenizer,
                    n=gsm8k_n,
                    max_tokens=gsm8k_max_tokens,
                    hook_ctx=hctx_g,
                    problems=gsm8k_problems,
                    existing_records=existing_rec,
                    prior_elapsed_sec=prior_gsm_elapsed,
                    progress_prefix=arm_name,
                    on_checkpoint=_on_c3b_ckpt,
                    checkpoint_every=checkpoint_every,
                )
            entry["gsm8k"] = gsm_res
            entry["vs_baseline"] = paired_eval_stats(
                base["gsm8k"]["records"], gsm_res["records"], seed=seed
            )
        arms[arm_name] = entry
        save_fn()

    # Compact headline spike comparison table
    spike_summary: dict[str, Any] = {}
    for arm_name in ("baseline_spikes", "ple_pos01_zero", "ple_pos01_cap_gate"):
        if arm_name in arms and "stream_spikes" in arms[arm_name]:
            sp = arms[arm_name]["stream_spikes"]
            tp = sp.get("target_probes", {})
            spike_summary[arm_name] = {
                "math_c0_pos1_s2_peak": tp.get("math_c0_pos1_s2", {}).get("peak"),
                "python_c0_pos0_s0_peak": tp.get("python_c0_pos0_s0", {}).get("peak"),
                "math_global_peak": sp.get("per_domain", {}).get("math", {}).get("global_peak"),
                "python_global_peak": sp.get("per_domain", {}).get("python", {}).get("global_peak"),
            }
    sec["spike_comparison"] = spike_summary
    sec["elapsed_sec"] = round(prior_sec_elapsed + (time.perf_counter() - t0), 2)
    save_fn()
    return sec


def run_qwen4_niah_section(
    model: nn.Module,
    tokenizer: Any,
    payload: dict[str, Any],
    save_fn: Callable[[], None],
    *,
    lengths: Sequence[int] = DEFAULT_NIAH_LENGTHS,
    depths: Sequence[float] = DEFAULT_NIAH_DEPTHS,
    trials_per_len: int = 40,
    distractor_frac: float = 0.5,
    max_tokens: int = 32,
    prefill_step_size: int = 512,
    seed: int = DEFAULT_SEED,
    only_arms: str | Collection[str] | None = None,
) -> dict[str, Any]:
    """`120`-trial `1k/4k/8k` Synthetic Passkey NIAH (`60` single-key + `60` 2-key distractor)."""
    print("\n================ [SECTION: qwen4_niah] ================", flush=True)
    t0 = time.perf_counter()
    arm_filter = _normalize_only_arms(only_arms)

    niah_specs: list[tuple[str, dict[str, Any]]] = [
        ("baseline", {}),
        ("skip_qsa_L31", {"skip_qsa_layers": [31]}),
        ("skip_qsa_L19", {"skip_qsa_layers": [19]}),
        ("skip_qsa_L35", {"skip_qsa_layers": [35]}),
        ("dn_z_lt_01", {"deltanet_z_threshold": 0.1}),
        ("dn_rand_matched", {"deltanet_rand_matched_thresh": 0.1, "seed": seed}),
        ("qsa_gate_lt_01", {"qsa_gate_threshold": 0.1}),
        ("qsa_rand_matched", {"qsa_rand_matched_thresh": 0.1, "seed": seed}),
    ]
    if arm_filter is not None and not any(_arm_selected_or_baseline(n, arm_filter) for n, _ in niah_specs):
        print("  [qwen4_niah] Skipping section (0 matching --only-arms)", flush=True)
        return payload.get("sections", {}).get("qwen4_niah", {})

    trials = build_niah_trials(
        tokenizer,
        lengths=lengths,
        depths=depths,
        trials_per_len=trials_per_len,
        distractor_frac=distractor_frac,
        seed=seed,
    )
    expected_total = len(trials)
    sec = payload.setdefault("sections", {}).setdefault("qwen4_niah", {})
    prior_sec_elapsed = float(sec.get("elapsed_sec", 0.0))
    sec["trial_config"] = {
        "lengths": [int(x) for x in lengths],
        "depths": [float(d) for d in depths],
        "trials_per_len": int(trials_per_len),
        "total_trials": expected_total,
        "distractor_frac": float(distractor_frac),
        "single_key_count": sum(1 for t in trials if t["trial_type"] == "single_key"),
        "two_key_distractor_count": sum(1 for t in trials if t["trial_type"] == "two_key_distractor"),
        "max_tokens": int(max_tokens),
        "prefill_step_size": int(prefill_step_size),
        "seed": int(seed),
    }
    arms = sec.setdefault("arms", {})

    for arm_name, hook_cfg in niah_specs:
        if not _arm_selected_or_baseline(arm_name, arm_filter):
            print(f"  [qwen4_niah] Skipping arm {arm_name} (not in --only-arms)", flush=True)
            continue
        if _arm_is_complete(arms, arm_name, min_niah_total=expected_total):
            print(f"  [qwen4_niah] Skipping completed arm {arm_name} (--resume)", flush=True)
            continue
        print(f"\n  [qwen4_niah] Running arm: {arm_name} ({hook_cfg})", flush=True)
        if hook_cfg:
            with P3HookContext(model, hook_cfg) as hctx:
                niah_res = eval_niah_greedy(
                    model,
                    tokenizer,
                    trials,
                    max_tokens=max_tokens,
                    prefill_step_size=prefill_step_size,
                    hook_ctx=hctx,
                    progress_prefix=arm_name,
                )
                mask_tel = hctx.get_mask_telemetry()
        else:
            niah_res = eval_niah_greedy(
                model,
                tokenizer,
                trials,
                max_tokens=max_tokens,
                prefill_step_size=prefill_step_size,
                hook_ctx=None,
                progress_prefix=arm_name,
            )
            mask_tel = {}

        entry: dict[str, Any] = {
            "status": "complete",
            "config": hook_cfg,
            "niah": niah_res,
            "mask_telemetry": mask_tel,
        }
        if arm_name != "baseline" and "baseline" in arms:
            base_recs = arms["baseline"]["niah"]["records"]
            arm_recs = niah_res["records"]
            entry["vs_baseline"] = paired_eval_stats(base_recs, arm_recs, seed=seed)
            by_len_stats: dict[str, Any] = {}
            for L in sorted({r["target_len"] for r in arm_recs}):
                b_l = [r for r in base_recs if r["target_len"] == L]
                a_l = [r for r in arm_recs if r["target_len"] == L]
                by_len_stats[str(L)] = paired_eval_stats(b_l, a_l, seed=seed)
            entry["vs_baseline_by_length"] = by_len_stats
            by_tt_stats: dict[str, Any] = {}
            for tt in sorted({r["trial_type"] for r in arm_recs}):
                b_t = [r for r in base_recs if r["trial_type"] == tt]
                a_t = [r for r in arm_recs if r["trial_type"] == tt]
                by_tt_stats[tt] = paired_eval_stats(b_t, a_t, seed=seed)
            entry["vs_baseline_by_trial_type"] = by_tt_stats
        arms[arm_name] = entry
        save_fn()

    h2h_pairs = [
        ("skip_qsa_L31_vs_skip_qsa_L19", "skip_qsa_L19", "skip_qsa_L31"),
        ("skip_qsa_L31_vs_skip_qsa_L35", "skip_qsa_L35", "skip_qsa_L31"),
        ("dn_z_lt_01_vs_dn_rand_matched", "dn_rand_matched", "dn_z_lt_01"),
        ("qsa_gate_lt_01_vs_qsa_rand_matched", "qsa_rand_matched", "qsa_gate_lt_01"),
    ]
    h2h: dict[str, Any] = {}
    for label, a_base, a_arm in h2h_pairs:
        if (
            a_base in arms
            and a_arm in arms
            and "niah" in arms[a_base]
            and "niah" in arms[a_arm]
        ):
            h2h[label] = paired_eval_stats(
                arms[a_base]["niah"]["records"], arms[a_arm]["niah"]["records"], seed=seed
            )
    sec["head_to_head"] = h2h
    sec["elapsed_sec"] = round(prior_sec_elapsed + (time.perf_counter() - t0), 2)
    save_fn()
    return sec


def run_qwen4_arc_section(
    model: nn.Module,
    tokenizer: Any,
    chunks_by_domain: dict[str, list[list[int]]],
    payload: dict[str, Any],
    save_fn: Callable[[], None],
    *,
    ple_cache: PrefillPLECache | None = None,
    arc_n: int = 200,
    seed: int = DEFAULT_SEED,
    problems: Sequence[dict[str, Any]] | None = None,
    only_arms: str | Collection[str] | None = None,
) -> dict[str, Any]:
    """Fast zero-decode ARC-Challenge (`N=200`, 1 prefill pass/item) across all Qwen4 P3 headline arms."""
    print("\n================ [SECTION: qwen4_arc] ================", flush=True)
    t0 = time.perf_counter()
    arm_filter = _normalize_only_arms(only_arms)

    arc_arm_names = QWEN4_SECTION_ARM_NAMES["qwen4_arc"]
    if arm_filter is not None and not any(_arm_selected_or_baseline(n, arm_filter) for n in arc_arm_names):
        print("  [qwen4_arc] Skipping section (0 matching --only-arms)", flush=True)
        return payload.get("sections", {}).get("qwen4_arc", {})

    sec = payload.setdefault("sections", {}).setdefault("qwen4_arc", {})
    prior_sec_elapsed = float(sec.get("elapsed_sec", 0.0))
    arms = sec.setdefault("arms", {})

    need_emp = any(
        _arm_selected(n, arm_filter) and not _arm_is_complete(arms, n, min_arc_n=arc_n)
        for n in ("ple_4kb_mean", "ple_4kb_rand_norm_matched")
    )
    need_df = (
        _arm_selected("ple_4kb_table_mean", arm_filter)
        and not _arm_is_complete(arms, "ple_4kb_table_mean", min_arc_n=arc_n)
    )
    emp_info = (
        compute_empirical_ple_mean(model, chunks_by_domain["english"][0], ple_cache=ple_cache)
        if need_emp
        else None
    )
    df_info = (
        compute_data_free_ple_table_mean(model, n_samples_per_head=4096, seed=seed)
        if need_df
        else None
    )

    arc_specs: list[tuple[str, dict[str, Any] | None]] = [
        ("baseline", {}),
        ("skip_qsa_L31", {"skip_qsa_layers": [31]}),
        ("skip_qsa_L19", {"skip_qsa_layers": [19]}),
        ("skip_qsa_L35", {"skip_qsa_layers": [35]}),
        ("skip_qsa_L27", {"skip_qsa_layers": [27]}),
        ("skip_qsa_L39", {"skip_qsa_layers": [39]}),
        ("skip_dn_L37", {"skip_deltanet_layers": [37]}),
        ("skip_dn_L36", {"skip_deltanet_layers": [36]}),
        ("qsa_L31_drop_lt_01", {"qsa_gate_threshold": 0.1, "qsa_gate_layers": [31]}),
        ("qsa_L31_drop_top5pct", {"qsa_drop_top_frac": 0.05, "qsa_gate_layers": [31]}),
        ("qsa_L31_drop_rand5pct", {"qsa_drop_rand_frac": 0.05, "qsa_gate_layers": [31], "seed": seed}),
        ("dn_z_lt_01", {"deltanet_z_threshold": 0.1}),
        ("dn_rand_matched", {"deltanet_rand_matched_thresh": 0.1, "seed": seed}),
        ("dn_pregate_mag_matched", {"deltanet_pregate_mag_matched_thresh": 0.1}),
        ("qsa_gate_lt_01", {"qsa_gate_threshold": 0.1}),
        ("qsa_rand_matched", {"qsa_rand_matched_thresh": 0.1, "seed": seed}),
        ("qsa_pregate_mag_matched", {"qsa_pregate_mag_matched_thresh": 0.1}),
        ("no_ple", {"ple_mode": "no_ple"}),
        (
            "ple_4kb_mean",
            (
                {"ple_zero_table_mode": "ple_4kb_mean", "ple_mean_vec": emp_info["mean_vec"]}
                if emp_info is not None
                else None
            ),
        ),
        (
            "ple_4kb_table_mean",
            (
                {"ple_zero_table_mode": "ple_4kb_table_mean", "ple_mean_vec": df_info["mean_vec"]}
                if df_info is not None
                else None
            ),
        ),
        (
            "ple_4kb_rand_norm_matched",
            (
                {
                    "ple_zero_table_mode": "ple_4kb_rand_norm_matched",
                    "ple_target_rms": emp_info["mean_vec_rms"],
                    "ple_embed_dim": emp_info["embed_dim"],
                    "ple_seed": seed,
                }
                if emp_info is not None
                else None
            ),
        ),
        ("ple_gate_respecting_norm", {"ple_mode": "ple_gate_respecting_norm"}),
        ("shuffled_ngram_emb", {"ple_mode": "shuffled_ngram_emb"}),
    ]

    for arm_name, hook_cfg in arc_specs:
        if not _arm_selected_or_baseline(arm_name, arm_filter):
            print(f"  [qwen4_arc] Skipping arm {arm_name} (not in --only-arms)", flush=True)
            continue
        if _arm_is_complete(arms, arm_name, min_arc_n=arc_n):
            print(f"  [qwen4_arc] Skipping completed arm {arm_name} (--resume)", flush=True)
            continue
        assert hook_cfg is not None
        print(f"\n  [qwen4_arc] Running arm: {arm_name}", flush=True)
        if hook_cfg:
            with P3HookContext(model, hook_cfg) as hctx:
                arc_res = eval_arc_challenge_logprob(
                    model,
                    tokenizer,
                    n=arc_n,
                    hook_ctx=hctx,
                    problems=problems,
                    progress_prefix=arm_name,
                )
        else:
            arc_res = eval_arc_challenge_logprob(
                model,
                tokenizer,
                n=arc_n,
                hook_ctx=None,
                problems=problems,
                progress_prefix=arm_name,
            )

        cfg_ser = {k: v for k, v in hook_cfg.items() if not isinstance(v, (mx.array, nn.Module))}
        entry: dict[str, Any] = {"status": "complete", "config": cfg_ser, "arc": arc_res}
        if arm_name != "baseline" and "baseline" in arms:
            entry["vs_baseline"] = paired_eval_stats(
                arms["baseline"]["arc"]["records"], arc_res["records"], seed=seed
            )
        arms[arm_name] = entry
        save_fn()

    h2h_pairs = [
        ("skip_qsa_L31_vs_skip_qsa_L19", "skip_qsa_L19", "skip_qsa_L31"),
        ("qsa_L31_drop_top5pct_vs_qsa_L31_drop_rand5pct", "qsa_L31_drop_rand5pct", "qsa_L31_drop_top5pct"),
        ("dn_z_lt_01_vs_dn_rand_matched", "dn_rand_matched", "dn_z_lt_01"),
        ("dn_z_lt_01_vs_dn_pregate_mag_matched", "dn_pregate_mag_matched", "dn_z_lt_01"),
        ("qsa_gate_lt_01_vs_qsa_rand_matched", "qsa_rand_matched", "qsa_gate_lt_01"),
        ("ple_4kb_mean_vs_ple_4kb_rand_norm_matched", "ple_4kb_rand_norm_matched", "ple_4kb_mean"),
        ("ple_4kb_table_mean_vs_ple_4kb_rand_norm_matched", "ple_4kb_rand_norm_matched", "ple_4kb_table_mean"),
    ]
    h2h: dict[str, Any] = {}
    for label, a_base, a_arm in h2h_pairs:
        if (
            a_base in arms
            and a_arm in arms
            and "arc" in arms[a_base]
            and "arc" in arms[a_arm]
        ):
            h2h[label] = paired_eval_stats(
                arms[a_base]["arc"]["records"], arms[a_arm]["arc"]["records"], seed=seed
            )
    sec["head_to_head"] = h2h
    sec["elapsed_sec"] = round(prior_sec_elapsed + (time.perf_counter() - t0), 2)
    save_fn()
    return sec


def run_qwen35_p3_section(
    model_id: str,
    payload: dict[str, Any],
    save_fn: Callable[[], None],
    *,
    section_key: str = "qwen35",
    gsm8k_n: int = 200,
    gsm8k_max_tokens: int = 384,
    arc_n: int = 200,
    seed: int = DEFAULT_SEED,
    model_and_tokenizer: tuple[nn.Module, Any] | None = None,
    chunks_by_domain: dict[str, list[list[int]]] | None = None,
    gsm8k_problems: Sequence[dict[str, Any]] | None = None,
    arc_problems: Sequence[dict[str, Any]] | None = None,
    check_baseline_floor: bool = True,
    only_arms: str | Collection[str] | None = None,
    checkpoint_every: int = 50,
) -> dict[str, Any]:
    """
    Claim 4 Cross-Model Replication on `Qwen3.5` (supports BOTH MoE
    `Qwen3.5-35B-A3B-4bit` AND dense BF16 `Qwen3.5-4B`):
      - Passive gate census across all layers (`attn_gate`, `dn_sigmoid_z`, `dn_abs_silu_z`,
        ShortGPT Block Influence, `attn_delta_ratio`).
      - All-Attention-layer AND non-L0 DeltaNet 3-domain PPL skip sweeps + Spearman rho & p.
      - Zero-cherry-picking auto-selected top-2 quietest & top-2 widest-open Attention &
        DeltaNet layer skips (3-domain PPL + GSM8K + ARC-Challenge) + quiet-vs-open h2h.
      - Channel denoising vs exact matched-sparsity random & pre-gate magnitude controls:
          * PRIMARY DeltaNet: `dn_abs_silu_z_lt_01` (`|silu(z)| < 0.1`),
            `dn_abs_silu_rand_matched`, `dn_abs_silu_pregate_mag_matched`.
          * SECONDARY DeltaNet: `dn_sigmoid_z_lt_01` (`sigmoid(z) < 0.1`, preserving `silu(z)`),
            `dn_rand_matched`.
          * Attention: `attn_gate_lt_01`, `attn_rand_matched`, `attn_pregate_mag_matched`.
    """
    print(f"\n================ [SECTION: {section_key} ({model_id})] ================", flush=True)
    arm_filter = _normalize_only_arms(only_arms)
    if arm_filter is not None and not _any_qwen35_arm_selected(arm_filter):
        print(f"  [{section_key}] Skipping section (0 matching --only-arms)", flush=True)
        return payload.get("sections", {}).get(section_key, {})

    t0 = time.perf_counter()
    mx.set_cache_limit(CACHE_LIMIT_BYTES)

    owns_model = model_and_tokenizer is None
    if model_and_tokenizer is None:
        from mlx_lm import load as mlx_load

        model, tokenizer = mlx_load(model_id)
    else:
        model, tokenizer = model_and_tokenizer

    try:
        if chunks_by_domain is None:
            chunks_by_domain = build_pinned_domain_chunks(tokenizer, n_chunks=4, chunk_len=512)

        sec = payload.setdefault("sections", {}).setdefault(section_key, {})
        prior_sec_elapsed = float(sec.get("elapsed_sec", 0.0))
        sec["model_id"] = model_id
        lm = getattr(getattr(model, "model", model), "language_model", getattr(model, "model", model))
        layers = list(lm.layers)
        sec["num_layers"] = len(layers)
        sec["attn_layer_indices"] = [i for i, l in enumerate(layers) if not getattr(l, "is_linear", False)]
        sec["dn_layer_indices"] = [i for i, l in enumerate(layers) if getattr(l, "is_linear", False)]
        arms = sec.setdefault("arms", {})

        # 1. Baseline (with incremental checkpointing + skip redundant PPL/GSM8K/ARC on resume)
        expected_doms = tuple(d for d in ("english", "math", "python") if d in chunks_by_domain)
        if not _arm_is_complete(
            arms,
            "baseline",
            min_gsm8k_n=(gsm8k_n if gsm8k_n > 0 else None),
            min_arc_n=(arc_n if arc_n > 0 else None),
        ):
            print(f"  [{section_key}] Running baseline...", flush=True)
            prev_base = copy.deepcopy(arms["baseline"]) if isinstance(arms.get("baseline"), dict) else {}
            if _has_complete_ppl(prev_base, expected_doms):
                base_ppl = prev_base["ppl"]
            else:
                base_ppl = eval_domains_ppl_with_pos2(model, chunks_by_domain)

            prev_base_gsm = prev_base.get("gsm8k") if isinstance(prev_base.get("gsm8k"), dict) else {}
            prev_base_arc = prev_base.get("arc") if isinstance(prev_base.get("arc"), dict) else None

            if gsm8k_n <= 0:
                if prev_base_gsm and int(prev_base_gsm.get("total", 0)) > 0:
                    base_gsm = prev_base_gsm
                else:
                    base_gsm = {
                        "correct": 0,
                        "total": 0,
                        "acc": 0.0,
                        "acc_pct": 0.0,
                        "records": [],
                        "complete": True,
                    }
            elif _has_complete_gsm8k(prev_base, gsm8k_n):
                base_gsm = prev_base_gsm
            else:
                existing_g = prev_base_gsm.get("records")
                prior_g_elapsed = float(prev_base_gsm.get("elapsed_sec", 0.0))

                def _on_base_ckpt(partial_gsm: dict[str, Any]) -> None:
                    b_ckpt = copy.deepcopy(prev_base)
                    b_ckpt.update(
                        {
                            "status": "in_progress",
                            "config": {},
                            "ppl": base_ppl,
                            "gsm8k": partial_gsm,
                        }
                    )
                    if prev_base_arc is not None:
                        b_ckpt["arc"] = prev_base_arc
                    arms["baseline"] = b_ckpt
                    save_fn()

                base_gsm = eval_gsm8k_p3(
                    model,
                    tokenizer,
                    n=gsm8k_n,
                    max_tokens=gsm8k_max_tokens,
                    check_baseline_floor=check_baseline_floor,
                    problems=gsm8k_problems,
                    existing_records=existing_g,
                    prior_elapsed_sec=prior_g_elapsed,
                    progress_prefix=f"{section_key}_baseline",
                    on_checkpoint=_on_base_ckpt,
                    checkpoint_every=checkpoint_every,
                )
                if arc_n > 0 and not _has_complete_arc(prev_base, arc_n):
                    b_mid = copy.deepcopy(prev_base)
                    b_mid.update(
                        {
                            "status": "in_progress",
                            "config": {},
                            "ppl": base_ppl,
                            "gsm8k": base_gsm,
                        }
                    )
                    arms["baseline"] = b_mid
                    save_fn()

            if arc_n <= 0:
                base_arc = prev_base_arc
            elif _has_complete_arc(prev_base, arc_n):
                base_arc = prev_base_arc
            else:
                base_arc = eval_arc_challenge_logprob(
                    model,
                    tokenizer,
                    n=arc_n,
                    problems=arc_problems,
                    progress_prefix=f"{section_key}_baseline",
                )

            base_done = copy.deepcopy(prev_base)
            base_done.update(
                {
                    "status": "complete",
                    "config": {},
                    "ppl": base_ppl,
                    "gsm8k": base_gsm,
                }
            )
            if base_arc is not None:
                base_done["arc"] = base_arc
            arms["baseline"] = base_done
            save_fn()

        base_ppl_map = _extract_ppl_map(arms["baseline"]["ppl"])
        base_pos2_map = _extract_ppl_map(arms["baseline"]["ppl"], "pos_ge_2_ppl")

        # 2. Passive census across all layers on the 3 pinned domains
        if "passive_census" not in sec or "selected_extreme_layers" not in sec:
            print(f"  [{section_key}] Running passive gate census...", flush=True)
            with Qwen35HookContext(model, {"passive_census": True}) as qctx:
                _ = eval_domains_ppl_with_pos2(model, chunks_by_domain, hook_ctx=qctx, verbose=False)
                census = qctx.summarize_census()
            selected = select_qwen35_extreme_layers(census, top_k=2, exclude_l0=True, dn_metric="abs_silu")
            sec["passive_census"] = census
            sec["selected_extreme_layers"] = selected
            print(f"  [{section_key}] Auto-selected extreme layers: {selected}", flush=True)
            save_fn()
        else:
            census = sec["passive_census"]
            selected = sec["selected_extreme_layers"]

        # 3a. All-Attention-layer 3-domain PPL skip sweep + Spearman rho
        if arm_filter is None:
            attn_sweep = sec.setdefault("attn_all_layers_ppl_sweep", {})
            skip_attn_ppl = attn_sweep.setdefault("skip_ppl_by_layer", {})
            for l_idx in sec["attn_layer_indices"]:
                if str(l_idx) in skip_attn_ppl:
                    continue
                print(f"  [{section_key}_sweep] Skip Attention L{l_idx} (3-domain PPL)...", flush=True)
                with Qwen35HookContext(model, {"skip_attn_layers": [l_idx]}) as qctx:
                    skip_attn_ppl[str(l_idx)] = eval_domains_ppl_with_pos2(
                        model,
                        chunks_by_domain,
                        hook_ctx=qctx,
                        baseline_ref=base_ppl_map,
                        baseline_pos2_ref=base_pos2_map,
                    )
                save_fn()

            attn_sweep["spearman_attn"] = _compute_sweep_spearman(
                census["layers"],
                skip_attn_ppl,
                base_ppl_map,
                layer_ids=sec["attn_layer_indices"],
                metric_keys=(
                    "attn_gate_mean",
                    "attn_gate_lt_01",
                    "block_influence",
                    "attn_delta_ratio",
                    "attn_gate_p99_over_mean",
                    "attn_gate_std_over_mean",
                    "attn_gate_gini",
                ),
                seed=seed,
            )
            save_fn()

            # 3b. All non-L0 DeltaNet layer 3-domain PPL skip sweep + Spearman rho
            dn_non_l0_ids = [i for i in sec["dn_layer_indices"] if i > 0]
            dn_sweep = sec.setdefault("dn_all_layers_ppl_sweep", {})
            skip_dn_ppl = dn_sweep.setdefault("skip_ppl_by_layer", {})
            for l_idx in dn_non_l0_ids:
                if str(l_idx) in skip_dn_ppl:
                    continue
                print(f"  [{section_key}_sweep] Skip DeltaNet L{l_idx} (3-domain PPL)...", flush=True)
                with Qwen35HookContext(model, {"skip_dn_layers": [l_idx]}) as qctx:
                    skip_dn_ppl[str(l_idx)] = eval_domains_ppl_with_pos2(
                        model,
                        chunks_by_domain,
                        hook_ctx=qctx,
                        baseline_ref=base_ppl_map,
                        baseline_pos2_ref=base_pos2_map,
                    )
                save_fn()

            dn_sweep["spearman_deltanet"] = _compute_sweep_spearman(
                census["layers"],
                skip_dn_ppl,
                base_ppl_map,
                layer_ids=dn_non_l0_ids,
                metric_keys=(
                    "dn_abs_silu_z_mean",
                    "dn_abs_silu_z_lt_01",
                    "dn_sigmoid_z_mean",
                    "dn_sigmoid_z_lt_01",
                    "block_influence",
                    "attn_delta_ratio",
                    "dn_abs_silu_z_p99_over_mean",
                    "dn_abs_silu_z_std_over_mean",
                    "dn_abs_silu_z_gini",
                ),
                seed=seed,
            )
            save_fn()

        # 4. Build auto-selected layer-skip + denoising + matched-control arm list
        q35_specs: list[tuple[str, dict[str, Any]]] = []
        for idx_i, l_id in enumerate(selected["quiet_attn_layers"], start=1):
            q35_specs.append((f"skip_attn_quiet_{idx_i}_L{l_id}", {"skip_attn_layers": [l_id]}))
        for idx_i, l_id in enumerate(selected["open_attn_layers"], start=1):
            q35_specs.append((f"skip_attn_open_{idx_i}_L{l_id}", {"skip_attn_layers": [l_id]}))
        for idx_i, l_id in enumerate(selected["quiet_dn_layers"], start=1):
            q35_specs.append((f"skip_dn_quiet_{idx_i}_L{l_id}", {"skip_dn_layers": [l_id]}))
        for idx_i, l_id in enumerate(selected["open_dn_layers"], start=1):
            q35_specs.append((f"skip_dn_open_{idx_i}_L{l_id}", {"skip_dn_layers": [l_id]}))

        # Denoising & matched-sparsity controls (PRIMARY: |silu(z)| < 0.1; SECONDARY: sigmoid(z) < 0.1)
        q35_specs.extend(
            [
                ("dn_abs_silu_z_lt_01", {"dn_abs_silu_z_threshold": 0.1}),
                ("dn_abs_silu_rand_matched", {"dn_abs_silu_rand_matched_thresh": 0.1, "seed": seed}),
                ("dn_abs_silu_pregate_mag_matched", {"dn_abs_silu_pregate_mag_matched_thresh": 0.1}),
                ("dn_sigmoid_z_lt_01", {"dn_sigmoid_z_threshold": 0.1}),
                ("dn_rand_matched", {"dn_rand_matched_thresh": 0.1, "seed": seed}),
                ("attn_gate_lt_01", {"attn_gate_threshold": 0.1}),
                ("attn_rand_matched", {"attn_rand_matched_thresh": 0.1, "seed": seed}),
                ("attn_pregate_mag_matched", {"attn_pregate_mag_matched_thresh": 0.1}),
            ]
        )

        for arm_name, hook_cfg in q35_specs:
            if not _arm_selected(arm_name, arm_filter):
                print(f"  [{section_key}] Skipping arm {arm_name} (not in --only-arms)", flush=True)
                continue
            if _arm_is_complete(
                arms,
                arm_name,
                min_gsm8k_n=(gsm8k_n if gsm8k_n > 0 else None),
                min_arc_n=(arc_n if arc_n > 0 else None),
            ):
                print(f"  [{section_key}] Skipping completed arm {arm_name} (--resume)", flush=True)
                continue
            print(f"\n  [{section_key}] Running arm: {arm_name} ({hook_cfg})", flush=True)
            prev_arm = copy.deepcopy(arms[arm_name]) if isinstance(arms.get(arm_name), dict) else {}
            prev_gsm = prev_arm.get("gsm8k") if isinstance(prev_arm.get("gsm8k"), dict) else {}
            existing_g = prev_gsm.get("records")
            prior_gsm_elapsed = float(prev_gsm.get("elapsed_sec", 0.0))
            prev_gsm_tel_snap = copy.deepcopy(prev_arm.get("mask_telemetry_gsm8k") or {})
            if (
                prev_arm.get("status") == "complete"
                and int(prev_gsm.get("total", 0)) == 200
                and gsm8k_n > 200
                and "mask_telemetry_gsm8k_n200" not in prev_arm
                and prev_gsm_tel_snap
            ):
                prev_arm["mask_telemetry_gsm8k_n200"] = copy.deepcopy(prev_gsm_tel_snap)
            prev_arc = prev_arm.get("arc") if isinstance(prev_arm.get("arc"), dict) else None
            prev_arc_tel = copy.deepcopy(prev_arm.get("mask_telemetry_arc") or {})
            has_prev_ppl = _has_complete_ppl(prev_arm, expected_doms)
            has_prev_gsm = gsm8k_n > 0 and _has_complete_gsm8k(prev_arm, gsm8k_n)
            has_prev_arc = arc_n > 0 and _has_complete_arc(prev_arm, arc_n)

            with Qwen35HookContext(model, hook_cfg) as qctx:
                if has_prev_ppl:
                    ppl_res = prev_arm["ppl"]
                    ppl_tel = copy.deepcopy(prev_arm.get("mask_telemetry_ppl") or {})
                else:
                    ppl_res = eval_domains_ppl_with_pos2(
                        model,
                        chunks_by_domain,
                        hook_ctx=qctx,
                        baseline_ref=base_ppl_map,
                        baseline_pos2_ref=base_pos2_map,
                    )
                    ppl_tel = qctx.get_mask_telemetry()
                    qctx.reset_telemetry()

                if gsm8k_n <= 0:
                    if prev_gsm and int(prev_gsm.get("total", 0)) > 0:
                        gsm_res = prev_gsm
                        gsm_tel = copy.deepcopy(prev_gsm_tel_snap)
                    else:
                        gsm_res = {
                            "correct": 0,
                            "total": 0,
                            "acc": 0.0,
                            "acc_pct": 0.0,
                            "records": [],
                            "complete": True,
                        }
                        gsm_tel = {}
                elif has_prev_gsm:
                    gsm_res = prev_gsm
                    gsm_tel = copy.deepcopy(prev_gsm_tel_snap)
                else:
                    def _on_q35_ckpt(partial_gsm: dict[str, Any]) -> None:
                        merged_gsm_tel = _merge_mask_telemetry(
                            prev_gsm_tel_snap, qctx.get_mask_telemetry()
                        )
                        arm_ckpt = copy.deepcopy(prev_arm)
                        arm_ckpt.update(
                            {
                                "status": "in_progress",
                                "config": hook_cfg,
                                "ppl": ppl_res,
                                "gsm8k": partial_gsm,
                                "mask_telemetry_ppl": ppl_tel,
                                "mask_telemetry_gsm8k": merged_gsm_tel,
                            }
                        )
                        if prev_arc is not None:
                            arm_ckpt["arc"] = prev_arc
                            arm_ckpt["mask_telemetry_arc"] = prev_arc_tel
                        arms[arm_name] = arm_ckpt
                        save_fn()

                    gsm_res = eval_gsm8k_p3(
                        model,
                        tokenizer,
                        n=gsm8k_n,
                        max_tokens=gsm8k_max_tokens,
                        hook_ctx=qctx,
                        problems=gsm8k_problems,
                        existing_records=existing_g,
                        prior_elapsed_sec=prior_gsm_elapsed,
                        progress_prefix=f"{section_key}_{arm_name}",
                        on_checkpoint=_on_q35_ckpt,
                        checkpoint_every=checkpoint_every,
                    )
                    gsm_tel = _merge_mask_telemetry(prev_gsm_tel_snap, qctx.get_mask_telemetry())
                    qctx.reset_telemetry()
                    if arc_n > 0 and not has_prev_arc:
                        arm_mid = copy.deepcopy(prev_arm)
                        arm_mid.update(
                            {
                                "status": "in_progress",
                                "config": hook_cfg,
                                "ppl": ppl_res,
                                "gsm8k": gsm_res,
                                "mask_telemetry_ppl": ppl_tel,
                                "mask_telemetry_gsm8k": gsm_tel,
                            }
                        )
                        arms[arm_name] = arm_mid
                        save_fn()

                if arc_n <= 0:
                    arc_res = prev_arc
                    arc_tel = prev_arc_tel
                elif has_prev_arc:
                    arc_res = prev_arc
                    arc_tel = prev_arc_tel
                else:
                    arc_res = eval_arc_challenge_logprob(
                        model,
                        tokenizer,
                        n=arc_n,
                        hook_ctx=qctx,
                        problems=arc_problems,
                        progress_prefix=f"{section_key}_{arm_name}",
                    )
                    arc_tel = qctx.get_mask_telemetry()
                    qctx.reset_telemetry()

                total_tel = _merge_mask_telemetry(
                    _merge_mask_telemetry(ppl_tel, gsm_tel), arc_tel
                )

            entry: dict[str, Any] = copy.deepcopy(prev_arm)
            entry.update(
                {
                    "status": "complete",
                    "config": hook_cfg,
                    "ppl": ppl_res,
                    "gsm8k": gsm_res,
                    "mask_telemetry_ppl": ppl_tel,
                    "mask_telemetry_gsm8k": gsm_tel,
                    "mask_telemetry_arc": arc_tel,
                    "mask_telemetry_total": total_tel,
                }
            )
            base_gsm_recs = arms.get("baseline", {}).get("gsm8k", {}).get("records")
            if base_gsm_recs and gsm_res.get("records"):
                entry["vs_baseline_gsm8k"] = paired_eval_stats(
                    base_gsm_recs, gsm_res["records"], seed=seed
                )
            if arc_res is not None:
                entry["arc"] = arc_res
                base_arc_recs = arms.get("baseline", {}).get("arc", {}).get("records")
                if base_arc_recs and arc_res.get("records"):
                    entry["vs_baseline_arc"] = paired_eval_stats(
                        base_arc_recs, arc_res["records"], seed=seed
                    )
            arms[arm_name] = entry
            save_fn()

        # Head-to-head layer-skip & channel-denoising controls
        h2h_pairs: list[tuple[str, str, str]] = []
        for qi, ql in enumerate(selected.get("quiet_attn_layers", ()), start=1):
            for oi, ol in enumerate(selected.get("open_attn_layers", ()), start=1):
                h2h_pairs.append(
                    (
                        f"skip_attn_quiet_{qi}_vs_open_{oi}",
                        f"skip_attn_open_{oi}_L{ol}",
                        f"skip_attn_quiet_{qi}_L{ql}",
                    )
                )
        for qi, ql in enumerate(selected.get("quiet_dn_layers", ()), start=1):
            for oi, ol in enumerate(selected.get("open_dn_layers", ()), start=1):
                h2h_pairs.append(
                    (
                        f"skip_dn_quiet_{qi}_vs_open_{oi}",
                        f"skip_dn_open_{oi}_L{ol}",
                        f"skip_dn_quiet_{qi}_L{ql}",
                    )
                )
        h2h_pairs.extend(
            [
                ("dn_abs_silu_z_lt_01_vs_rand", "dn_abs_silu_rand_matched", "dn_abs_silu_z_lt_01"),
                ("dn_abs_silu_z_lt_01_vs_pregate_mag", "dn_abs_silu_pregate_mag_matched", "dn_abs_silu_z_lt_01"),
                ("dn_sigmoid_z_lt_01_vs_rand", "dn_rand_matched", "dn_sigmoid_z_lt_01"),
                ("attn_gate_lt_01_vs_rand", "attn_rand_matched", "attn_gate_lt_01"),
                ("attn_gate_lt_01_vs_pregate_mag", "attn_pregate_mag_matched", "attn_gate_lt_01"),
            ]
        )
        h2h: dict[str, Any] = {}
        for label, a_base, a_arm in h2h_pairs:
            if a_base in arms and a_arm in arms:
                comp: dict[str, Any] = {}
                b_g_recs = arms[a_base].get("gsm8k", {}).get("records")
                a_g_recs = arms[a_arm].get("gsm8k", {}).get("records")
                if b_g_recs and a_g_recs:
                    comp["gsm8k"] = paired_eval_stats(b_g_recs, a_g_recs, seed=seed)
                b_a_recs = arms[a_base].get("arc", {}).get("records")
                a_a_recs = arms[a_arm].get("arc", {}).get("records")
                if b_a_recs and a_a_recs:
                    comp["arc"] = paired_eval_stats(b_a_recs, a_a_recs, seed=seed)
                if comp:
                    h2h[label] = comp
        sec["head_to_head"] = h2h
        sec["elapsed_sec"] = round(prior_sec_elapsed + (time.perf_counter() - t0), 2)
        save_fn()
        return sec
    finally:
        if owns_model:
            del model, tokenizer
            clear_mem()


# ---------------------------------------------------------------------------
# 11. CLI Entrypoint (`--sections`, `--resume`, Atomic Checkpointing)
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paper #2 (P3) Kill-Gate Harness for Qwen4-35B-A3B & Qwen3.5."
    )
    parser.add_argument(
        "--sections",
        type=str,
        default=",".join(ALL_SECTIONS),
        help=(
            "Comma-separated sections to run from: "
            + ",".join(ALL_SECTIONS)
            + " (or 'all')."
        ),
    )
    parser.add_argument(
        "--only-arms",
        type=str,
        default="",
        help=(
            "Optional comma-separated allowlist of arm names to execute across selected sections "
            "(e.g. 'baseline,dn_z_lt_01,dn_pregate_mag_matched' or 'qsa_L31_drop_rand5pct'). "
            "Empty (default) runs all arms."
        ),
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH, help="Output JSON checkpoint path.")
    parser.add_argument("--resume", action="store_true", help="Resume from existing --out checkpoint.")
    parser.add_argument("--gsm8k-n", type=int, default=200, help="GSM8K test items per arm (default 200; supports 500).")
    parser.add_argument("--gsm8k-max-tokens", type=int, default=384, help="Max decode tokens for GSM8K.")
    parser.add_argument(
        "--niah-trials-per-len",
        type=int,
        default=40,
        help="NIAH trials per length (default 40 = 8 per depth x 5 depths x 3 lengths = 120).",
    )
    parser.add_argument("--niah-lengths", type=str, default="1024,4096,8192", help="Comma-separated NIAH lengths.")
    parser.add_argument("--niah-distractor-frac", type=float, default=0.5, help="Fraction of 2-key distractor NIAH trials.")
    parser.add_argument("--niah-max-tokens", type=int, default=32, help="Max decode tokens for NIAH.")
    parser.add_argument("--niah-prefill-step-size", type=int, default=512, help="Prefill step size for NIAH.")
    parser.add_argument("--arc-n", type=int, default=200, help="ARC-Challenge items for qwen4_arc & qwen35 (default 200).")
    parser.add_argument("--c3b-run-gsm8k", action="store_true", help="Also run GSM8K on qwen4_c3b pos=0/1 arms.")
    parser.add_argument("--skip-c1-ppl-sweep", action="store_true", help="Skip the 39-layer full-stack PPL sweep in qwen4_c1.")
    parser.add_argument("--qwen4-model-path", type=Path, default=None, help="Optional local Qwen4 snapshot path.")
    parser.add_argument(
        "--qwen35-model-id",
        type=str,
        default=DEFAULT_QWEN35_MODEL_ID,
        help="HuggingFace/local model ID for Claim 4 (e.g. mlx-community/Qwen3.5-35B-A3B-4bit or Qwen3.5-4B BF16).",
    )
    parser.add_argument("--qwen35-section-key", type=str, default="qwen35", help="JSON key for Qwen3.5 section.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Global deterministic seed.")
    return parser.parse_args(argv)


def _resolve_sections(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(ALL_SECTIONS)
    chosen = [s.strip() for s in raw.split(",") if s.strip()]
    invalid = [s for s in chosen if s not in ALL_SECTIONS]
    if invalid:
        raise ValueError(f"Unknown --sections {invalid!r}; valid choices: {list(ALL_SECTIONS)}")
    return chosen


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    sections = _resolve_sections(args.sections)
    only_arms = _normalize_only_arms(args.only_arms)
    _validate_only_arms_for_sections(only_arms, sections)
    niah_lengths = tuple(int(x.strip()) for x in args.niah_lengths.split(",") if x.strip())

    out_path: Path = args.out
    if args.resume and out_path.is_file():
        with open(out_path, "r", encoding="utf-8") as f:
            payload: dict[str, Any] = json.load(f)
        print(f"[resume] Loaded existing checkpoint from {out_path}", flush=True)
    else:
        payload = {
            "meta": {
                "script": "src/qwen4_p3_killgate.py",
                "seed": int(args.seed),
                "cache_limit_bytes": CACHE_LIMIT_BYTES,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            "sections": {},
        }

    payload.setdefault("meta", {})["last_updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    payload["meta"]["requested_sections"] = sections

    def _save() -> None:
        payload["meta"]["last_updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        payload["meta"]["all_metrics_finite"] = all_metrics_finite(payload)
        save_json_atomic(out_path, payload)

    mx.set_cache_limit(CACHE_LIMIT_BYTES)

    # Phase 1: Qwen4 sections (released cleanly BEFORE loading Qwen3.5!)
    want_qwen4 = [s for s in sections if s in QWEN4_SECTIONS]
    if want_qwen4:
        model_dir = args.qwen4_model_path if args.qwen4_model_path is not None else resolve_local_snapshot(REPO_ID)
        from mlx_lm.tokenizer_utils import load as load_tokenizer

        q4_tok_pre = load_tokenizer(model_dir)
        chunks_by_domain = build_pinned_domain_chunks(q4_tok_pre, n_chunks=4, chunk_len=512)
        del q4_tok_pre

        ple_cache = None
        if any(s in ("qwen4_c1", "qwen4_c2", "qwen4_c3a", "qwen4_c3b", "qwen4_arc") for s in want_qwen4):
            catalog = build_tensor_catalog(model_dir)
            ple_cache = prepopulate_ple_cache_before_load(model_dir, catalog, chunks_by_domain)

        q4_model, q4_tok, _ = load_qwen4_pass2(
            model_path=model_dir, eval_weights=True, cache_limit_bytes=CACHE_LIMIT_BYTES
        )
        advise_ple_mmaps(q4_model, random_access=True, dontneed=False)

        try:
            if "qwen4_c1" in want_qwen4:
                run_qwen4_c1_section(
                    q4_model,
                    q4_tok,
                    chunks_by_domain,
                    payload,
                    _save,
                    ple_cache=ple_cache,
                    gsm8k_n=args.gsm8k_n,
                    gsm8k_max_tokens=args.gsm8k_max_tokens,
                    include_full_ppl_sweep=not args.skip_c1_ppl_sweep,
                    seed=args.seed,
                    only_arms=only_arms,
                )
            if "qwen4_c2" in want_qwen4:
                run_qwen4_c2_section(
                    q4_model,
                    q4_tok,
                    chunks_by_domain,
                    payload,
                    _save,
                    ple_cache=ple_cache,
                    gsm8k_n=args.gsm8k_n,
                    gsm8k_max_tokens=args.gsm8k_max_tokens,
                    seed=args.seed,
                    only_arms=only_arms,
                )
            if "qwen4_c3a" in want_qwen4:
                run_qwen4_c3a_section(
                    q4_model,
                    q4_tok,
                    chunks_by_domain,
                    payload,
                    _save,
                    ple_cache=ple_cache,
                    gsm8k_n=args.gsm8k_n,
                    gsm8k_max_tokens=args.gsm8k_max_tokens,
                    seed=args.seed,
                    only_arms=only_arms,
                )
            if "qwen4_c3b" in want_qwen4:
                run_qwen4_c3b_section(
                    q4_model,
                    q4_tok,
                    chunks_by_domain,
                    payload,
                    _save,
                    ple_cache=ple_cache,
                    run_gsm8k=args.c3b_run_gsm8k,
                    gsm8k_n=args.gsm8k_n,
                    gsm8k_max_tokens=args.gsm8k_max_tokens,
                    seed=args.seed,
                    only_arms=only_arms,
                )
            if "qwen4_niah" in want_qwen4:
                run_qwen4_niah_section(
                    q4_model,
                    q4_tok,
                    payload,
                    _save,
                    lengths=niah_lengths,
                    depths=DEFAULT_NIAH_DEPTHS,
                    trials_per_len=args.niah_trials_per_len,
                    distractor_frac=args.niah_distractor_frac,
                    max_tokens=args.niah_max_tokens,
                    prefill_step_size=args.niah_prefill_step_size,
                    seed=args.seed,
                    only_arms=only_arms,
                )
            if "qwen4_arc" in want_qwen4:
                run_qwen4_arc_section(
                    q4_model,
                    q4_tok,
                    chunks_by_domain,
                    payload,
                    _save,
                    ple_cache=ple_cache,
                    arc_n=args.arc_n,
                    seed=args.seed,
                    only_arms=only_arms,
                )
        finally:
            close_qwen4_ple(q4_model)
            del q4_model, q4_tok
            if ple_cache is not None:
                ple_cache.clear()
                del ple_cache
            clear_mem()

    # Phase 2: Claim 4 Qwen3.5 section (clean RAM slate!)
    if "qwen35" in sections:
        run_qwen35_p3_section(
            args.qwen35_model_id,
            payload,
            _save,
            section_key=args.qwen35_section_key,
            gsm8k_n=args.gsm8k_n,
            gsm8k_max_tokens=args.gsm8k_max_tokens,
            arc_n=args.arc_n,
            seed=args.seed,
            only_arms=only_arms,
        )

    _save()
    bad_paths = collect_non_finite_paths(payload)
    if bad_paths:
        raise RuntimeError(f"Non-finite metrics detected in {out_path}: {bad_paths[:10]}")
    print(f"\n[DONE] Saved verified finite P3 kill-gate artifact to {out_path}", flush=True)


if __name__ == "__main__":
    main()
