"""CPU-only verification tests for paper/scripts/generate_artifacts.py (run via barm-paper/.venv)."""

from __future__ import annotations

import copy
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "paper" / "scripts"
RESULTS_DIR = PROJECT_ROOT / "results"
PAPER_DIR = PROJECT_ROOT / "paper"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import generate_artifacts as ga  # noqa: E402


_MACRO_RE = re.compile(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$")


def _parse_metrics_tex(path: Path) -> dict[str, str]:
    macros: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = _MACRO_RE.match(line.strip())
        if m:
            macros[m.group(1)] = m.group(2)
    return macros


def _extract_table_data_rows(tex: str) -> list[str]:
    rows: list[str] = []
    in_body = False
    for ln in tex.splitlines():
        s = ln.strip()
        if s == r"\midrule":
            in_body = True
            continue
        if s == r"\bottomrule":
            break
        if in_body and s and not s.startswith(r"\cmidrule"):
            rows.append(s)
    return rows


def _extend_records(
    recs_200: list[dict[str, Any]],
    n_extra: int,
    n_ok: int,
) -> list[dict[str, Any]]:
    out = copy.deepcopy(recs_200)
    assert len(out) == 200
    for j in range(n_extra):
        idx = 200 + j
        ok = j < n_ok
        out.append({"idx": idx, "gold": "42", "pred": "42" if ok else "0", "ok": ok})
    return out


def _make_gsm_entry(recs: list[dict[str, Any]], elapsed_sec: float = 100.0) -> dict[str, Any]:
    s = ga.summarize_records(recs)
    s["elapsed_sec"] = elapsed_sec
    s["complete"] = True
    return s


def _make_synthetic_qwen35_section() -> dict[str, Any]:
    """Build a realistic 32-layer dense BF16 Qwen3.5-4B section matching run_qwen35_p3_section."""
    num_layers = 32
    attn_ids = [3, 7, 11, 15, 19, 23, 27, 31]
    dn_ids = [i for i in range(num_layers) if i not in attn_ids]
    dn_non_l0 = [i for i in dn_ids if i > 0]

    census_layers: dict[str, Any] = {}
    for l in range(num_layers):
        is_lin = l in dn_ids
        if not is_lin:
            gm = 0.15 + 0.05 * attn_ids.index(l)
            census_layers[str(l)] = {
                "layer_idx": l,
                "is_linear": False,
                "block_influence": round(0.10 + 0.01 * l, 4),
                "attn_delta_ratio": round(0.20 + 0.005 * l, 4),
                "attn_gate_mean": round(gm, 4),
                "attn_gate_std": 0.12,
                "attn_gate_lt_01": round(max(0.01, 0.65 - 0.08 * attn_ids.index(l)), 4),
                "attn_gate_p99": 0.85,
                "attn_gate_p99_over_mean": round(0.85 / gm, 4),
                "attn_gate_std_over_mean": round(0.12 / gm, 4),
                "attn_gate_gini": 0.35,
            }
        else:
            gm = 0.25 + 0.01 * l
            census_layers[str(l)] = {
                "layer_idx": l,
                "is_linear": True,
                "block_influence": round(0.08 + 0.004 * l, 4),
                "attn_delta_ratio": round(0.18 + 0.003 * l, 4),
                "dn_sigmoid_z_mean": round(0.30 + 0.01 * l, 4),
                "dn_sigmoid_z_std": 0.15,
                "dn_sigmoid_z_lt_01": round(max(0.02, 0.45 - 0.01 * l), 4),
                "dn_abs_silu_z_mean": round(gm, 4),
                "dn_abs_silu_z_std": 0.14,
                "dn_abs_silu_z_lt_01": round(max(0.02, 0.50 - 0.012 * l), 4),
                "dn_abs_silu_z_p99": 1.4,
                "dn_abs_silu_z_p99_over_mean": round(1.4 / gm, 4),
                "dn_abs_silu_z_std_over_mean": round(0.14 / gm, 4),
                "dn_abs_silu_z_gini": 0.30,
            }

    selected = {
        "quiet_attn_layers": [3, 7],
        "open_attn_layers": [31, 27],
        "quiet_dn_layers": [1, 2],
        "open_dn_layers": [30, 29],
        "quiet_dn_layers_sigmoid": [1, 2],
        "open_dn_layers_sigmoid": [30, 29],
        "dn_selection_metric": "abs_silu",
    }

    def _ppl(e_d: float, m_d: float, p_d: float, is_base: bool = False) -> dict[str, Any]:
        out = {
            "english": {"ppl": round(11.50 + e_d, 4), "pos_ge_2_ppl": round(11.30 + e_d, 4)},
            "math": {"ppl": round(1.85 + m_d, 4), "pos_ge_2_ppl": round(1.80 + m_d, 4)},
            "python": {"ppl": round(4.20 + p_d, 4), "pos_ge_2_ppl": round(4.10 + p_d, 4)},
        }
        if not is_base:
            out["english"]["delta_ppl"] = round(e_d, 4)
            out["math"]["delta_ppl"] = round(m_d, 4)
            out["python"]["delta_ppl"] = round(p_d, 4)
        return out

    skip_attn_ppl = {str(l): _ppl(0.2 + 0.05 * i, 0.02 * i, 0.04 * i) for i, l in enumerate(attn_ids)}
    skip_dn_ppl = {str(l): _ppl(0.1 + 0.03 * i, 0.01 * i, 0.02 * i) for i, l in enumerate(dn_non_l0)}

    def _sp_block(mkeys: list[str], rho_base: float) -> dict[str, Any]:
        corrs: dict[str, Any] = {}
        for k_i, mk in enumerate(mkeys):
            r = round(rho_base + 0.03 * k_i, 3)
            corrs[mk] = {
                "english_delta_ppl": {"rho": r, "p_value": 0.42},
                "math_delta_ppl": {"rho": r, "p_value": 0.51},
                "python_delta_ppl": {"rho": r, "p_value": 0.48},
                "mean_delta_ppl": {"rho": r, "p_value": 0.45},
            }
        return {"n_layers": 8, "correlations": corrs}

    def _recs(n: int, n_ok: int) -> list[dict[str, Any]]:
        return [{"idx": i, "ok": (i < n_ok)} for i in range(n)]

    base_g = _recs(200, 170)
    base_a = _recs(200, 168)

    arm_outcomes: dict[str, tuple[int, int, tuple[float, float, float], dict[str, Any]]] = {
        "skip_attn_quiet_1_L3": (120, 160, (0.50, 0.08, 0.12), {}),
        "skip_attn_quiet_2_L7": (145, 162, (0.35, 0.05, 0.09), {}),
        "skip_attn_open_1_L31": (166, 166, (0.75, 0.10, 0.22), {}),
        "skip_attn_open_2_L27": (164, 165, (0.60, 0.09, 0.18), {}),
        "skip_dn_quiet_1_L1": (140, 161, (1.10, 0.12, 0.25), {}),
        "skip_dn_quiet_2_L2": (150, 163, (0.80, 0.09, 0.20), {}),
        "skip_dn_open_1_L30": (169, 167, (0.25, 0.03, 0.05), {}),
        "skip_dn_open_2_L29": (168, 167, (0.28, 0.04, 0.06), {}),
        "dn_abs_silu_z_lt_01": (165, 162, (0.22, -0.004, 0.11), {"deltanet": {"overall": {"dropped_frac": 0.182}}}),
        "dn_abs_silu_rand_matched": (110, 148, (9.50, 0.90, 2.40), {"deltanet": {"overall": {"dropped_frac": 0.185}}}),
        "dn_abs_silu_pregate_mag_matched": (168, 166, (0.45, 0.04, 0.19), {"deltanet": {"overall": {"dropped_frac": 0.190}}}),
        "dn_sigmoid_z_lt_01": (160, 159, (0.40, 0.01, 0.15), {"deltanet": {"overall": {"dropped_frac": 0.125}}}),
        "dn_rand_matched": (125, 150, (6.20, 0.65, 1.80), {"deltanet": {"overall": {"dropped_frac": 0.128}}}),
        "attn_gate_lt_01": (169, 167, (-0.12, -0.008, -0.01), {"attn": {"overall": {"dropped_frac": 0.075}}}),
        "attn_rand_matched": (168, 166, (0.14, 0.002, 0.01), {"attn": {"overall": {"dropped_frac": 0.076}}}),
        "attn_pregate_mag_matched": (170, 167, (0.01, -0.003, -0.002), {"attn": {"overall": {"dropped_frac": 0.077}}}),
    }

    arms: dict[str, Any] = {
        "baseline": {
            "status": "complete",
            "config": {},
            "ppl": _ppl(0.0, 0.0, 0.0, is_base=True),
            "gsm8k": _make_gsm_entry(base_g),
            "arc": _make_gsm_entry(base_a),
        }
    }
    for an, (g_ok, a_ok, (de, dm, dp), tel_p) in arm_outcomes.items():
        gr = _recs(200, g_ok)
        ar = _recs(200, a_ok)
        arms[an] = {
            "status": "complete",
            "config": {},
            "ppl": _ppl(de, dm, dp),
            "gsm8k": _make_gsm_entry(gr),
            "arc": _make_gsm_entry(ar),
            "mask_telemetry_ppl": tel_p,
            "mask_telemetry_gsm8k": tel_p,
            "mask_telemetry_arc": tel_p,
            "mask_telemetry_total": tel_p,
            "vs_baseline_gsm8k": ga.pair_records_slice(base_g, gr, 0, 200),
            "vs_baseline_arc": ga.pair_records_slice(base_a, ar, 0, 200),
        }

    h2h_specs = [
        ("skip_attn_quiet_1_vs_open_1", "skip_attn_open_1_L31", "skip_attn_quiet_1_L3"),
        ("skip_attn_quiet_1_vs_open_2", "skip_attn_open_2_L27", "skip_attn_quiet_1_L3"),
        ("skip_attn_quiet_2_vs_open_1", "skip_attn_open_1_L31", "skip_attn_quiet_2_L7"),
        ("skip_attn_quiet_2_vs_open_2", "skip_attn_open_2_L27", "skip_attn_quiet_2_L7"),
        ("skip_dn_quiet_1_vs_open_1", "skip_dn_open_1_L30", "skip_dn_quiet_1_L1"),
        ("skip_dn_quiet_1_vs_open_2", "skip_dn_open_2_L29", "skip_dn_quiet_1_L1"),
        ("skip_dn_quiet_2_vs_open_1", "skip_dn_open_1_L30", "skip_dn_quiet_2_L2"),
        ("skip_dn_quiet_2_vs_open_2", "skip_dn_open_2_L29", "skip_dn_quiet_2_L2"),
        ("dn_abs_silu_z_lt_01_vs_rand", "dn_abs_silu_rand_matched", "dn_abs_silu_z_lt_01"),
        ("dn_abs_silu_z_lt_01_vs_pregate_mag", "dn_abs_silu_pregate_mag_matched", "dn_abs_silu_z_lt_01"),
        ("dn_sigmoid_z_lt_01_vs_rand", "dn_rand_matched", "dn_sigmoid_z_lt_01"),
        ("attn_gate_lt_01_vs_rand", "attn_rand_matched", "attn_gate_lt_01"),
        ("attn_gate_lt_01_vs_pregate_mag", "attn_pregate_mag_matched", "attn_gate_lt_01"),
    ]
    h2h: dict[str, Any] = {}
    for lbl, a_base, a_arm in h2h_specs:
        h2h[lbl] = {
            "gsm8k": ga.pair_records_slice(arms[a_base]["gsm8k"]["records"], arms[a_arm]["gsm8k"]["records"], 0, 200),
            "arc": ga.pair_records_slice(arms[a_base]["arc"]["records"], arms[a_arm]["arc"]["records"], 0, 200),
        }

    return {
        "model_id": "mlx-community/Qwen3.5-4B-bf16",
        "num_layers": num_layers,
        "attn_layer_indices": attn_ids,
        "dn_layer_indices": dn_ids,
        "passive_census": {"layers": census_layers},
        "selected_extreme_layers": selected,
        "attn_all_layers_ppl_sweep": {
            "skip_ppl_by_layer": skip_attn_ppl,
            "spearman_attn": _sp_block(
                ["attn_gate_mean", "block_influence", "attn_gate_gini", "attn_delta_ratio"], -0.15
            ),
        },
        "dn_all_layers_ppl_sweep": {
            "skip_ppl_by_layer": skip_dn_ppl,
            "spearman_deltanet": _sp_block(
                ["dn_abs_silu_z_mean", "block_influence", "dn_abs_silu_z_gini", "attn_delta_ratio"], -0.10
            ),
        },
        "arms": arms,
        "head_to_head": h2h,
        "elapsed_sec": 321.5,
    }


class TestGenerateArtifactsMixedNAndOption1(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Use frozen pre-extension v1 N=200 backup as the synthetic base fixture;
        # live post-Option-1 qwen4_p3_killgate.json is verified separately below.
        cls.live_kg_path = RESULTS_DIR / "qwen4_p3_killgate.v1_n200_backup.json"
        cls.live_kg = json.loads(cls.live_kg_path.read_text(encoding="utf-8"))
        cls.actual_live_kg_path = RESULTS_DIR / "qwen4_p3_killgate.json"
        cls.live_macros = _parse_metrics_tex(PAPER_DIR / "generated" / "metrics.tex")
        cls.live_manifest = json.loads((PAPER_DIR / "generated" / "artifact_manifest.json").read_text(encoding="utf-8"))
        cls.live_tables = {
            p.name: p.read_text(encoding="utf-8") for p in sorted((PAPER_DIR / "tables").glob("*.tex"))
        }
        with tempfile.TemporaryDirectory() as td:
            base_out = Path(td)
            ga.main(["--strict", "--killgate-json", str(cls.live_kg_path), "--out-dir", str(base_out)])
            cls.v1_macros = _parse_metrics_tex(base_out / "generated" / "metrics.tex")
            cls.v1_manifest = json.loads((base_out / "generated" / "artifact_manifest.json").read_text(encoding="utf-8"))
            cls.v1_tables = {
                p.name: p.read_text(encoding="utf-8") for p in sorted((base_out / "tables").glob("*.tex"))
            }

    def test_live_n200_baseline_strict_identical(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            ga.main(["--strict", "--killgate-json", str(self.live_kg_path), "--out-dir", str(out_dir)])
            man = json.loads((out_dir / "generated" / "artifact_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["total_macros"], 500)
            self.assertEqual(man["live_macros"], 500)
            self.assertEqual(man["pending_macros_count"], 0)
            self.assertNotIn("tab_c4_qwen35.tex", man["tables"])
            self.assertNotIn("fig6_qwen35_replication", man["figures"])
            self.assertNotIn("n500_replication", man)
            self.assertEqual(man["holm_bonferroni_families"], self.v1_manifest["holm_bonferroni_families"])
            self.assertEqual(_parse_metrics_tex(out_dir / "generated" / "metrics.tex"), self.v1_macros)
            for fname, expected_tex in self.v1_tables.items():
                self.assertEqual((out_dir / "tables" / fname).read_text(encoding="utf-8"), expected_tex)

    def test_live_post_option1_strict_identical(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            ga.main(["--strict", "--killgate-json", str(self.actual_live_kg_path), "--out-dir", str(out_dir)])
            man = json.loads((out_dir / "generated" / "artifact_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["total_macros"], 841)
            self.assertEqual(man["live_macros"], 841)
            self.assertEqual(man["pending_macros_count"], 0)
            self.assertEqual(man["tables"], sorted(self.live_tables.keys()))
            self.assertIn("tab_c4_qwen35.tex", man["tables"])
            self.assertIn("fig6_qwen35_replication", man["figures"])
            self.assertIn("n500_replication", man)
            self.assertEqual(_parse_metrics_tex(out_dir / "generated" / "metrics.tex"), self.live_macros)
            for fname, expected_tex in self.live_tables.items():
                self.assertEqual((out_dir / "tables" / fname).read_text(encoding="utf-8"), expected_tex)

    def test_mixed_n500_pins_all_primary_n200_and_emits_exact_n500_n300(self) -> None:
        synth = copy.deepcopy(self.live_kg)
        # Deliberately extreme idx 200..499 outcomes to expose ANY mixed-N leakage immediately
        base_500 = _extend_records(synth["qwen4_baseline"]["gsm8k"]["records"], 300, 180)  # 60.0% held-out -> 73.4% total
        zlt_500 = _extend_records(synth["sections"]["qwen4_c2"]["arms"]["dn_z_lt_01"]["gsm8k"]["records"], 300, 270)  # 90.0% -> 90.4%
        pre_500 = _extend_records(synth["sections"]["qwen4_c2"]["arms"]["dn_pregate_mag_matched"]["gsm8k"]["records"], 300, 210)  # 70.0% -> 80.2%
        ple_500 = _extend_records(synth["sections"]["qwen4_c3a"]["arms"]["ple_4kb_mean"]["gsm8k"]["records"], 300, 150)  # 50.0% -> 65.0%

        synth["qwen4_baseline"]["gsm8k"] = _make_gsm_entry(base_500)
        synth["sections"]["qwen4_c1"]["arms"]["baseline"]["gsm8k"] = _make_gsm_entry(base_500)

        c2_arms = synth["sections"]["qwen4_c2"]["arms"]
        # Snapshot N=200 mask telemetry & shift aggregate N=500 drop fraction to prove 0.00% drift
        c2_arms["dn_z_lt_01"]["mask_telemetry_gsm8k_n200"] = copy.deepcopy(
            c2_arms["dn_z_lt_01"]["mask_telemetry_gsm8k"]
        )
        c2_arms["dn_z_lt_01"]["mask_telemetry_gsm8k"]["deltanet"]["overall"]["dropped_frac"] = 0.333333
        c2_arms["dn_pregate_mag_matched"]["mask_telemetry_gsm8k_n200"] = copy.deepcopy(
            c2_arms["dn_pregate_mag_matched"]["mask_telemetry_gsm8k"]
        )
        c2_arms["dn_pregate_mag_matched"]["mask_telemetry_gsm8k"]["deltanet"]["overall"]["dropped_frac"] = 0.444444
        c2_arms["dn_z_lt_01"]["gsm8k"] = _make_gsm_entry(zlt_500)
        c2_arms["dn_z_lt_01"]["vs_baseline"] = ga.pair_records_slice(base_500, zlt_500, 0, 500)
        c2_arms["dn_pregate_mag_matched"]["gsm8k"] = _make_gsm_entry(pre_500)
        c2_arms["dn_pregate_mag_matched"]["vs_baseline"] = ga.pair_records_slice(base_500, pre_500, 0, 500)
        synth["sections"]["qwen4_c2"]["head_to_head"]["dn_z_lt_01_vs_dn_pregate_mag_matched"] = (
            ga.pair_records_slice(pre_500, zlt_500, 0, 500)
        )

        c3a_arms = synth["sections"]["qwen4_c3a"]["arms"]
        c3a_arms["ple_4kb_mean"]["gsm8k"] = _make_gsm_entry(ple_500)
        c3a_arms["ple_4kb_mean"]["vs_baseline"] = ga.pair_records_slice(base_500, ple_500, 0, 500)

        with tempfile.TemporaryDirectory() as td:
            synth_path = Path(td) / "synth_n500.json"
            out_dir = Path(td) / "paper_out"
            synth_path.write_text(json.dumps(synth), encoding="utf-8")
            ga.main(["--strict", "--killgate-json", str(synth_path), "--out-dir", str(out_dir)])

            man = json.loads((out_dir / "generated" / "artifact_manifest.json").read_text(encoding="utf-8"))
            macros = _parse_metrics_tex(out_dir / "generated" / "metrics.tex")
            self.assertEqual(man["pending_macros_count"], 0)

            # 1. ZERO mixed-N drift across ALL 500 original primary N=200 macros!
            for k, v_exp in self.v1_macros.items():
                self.assertEqual(
                    macros.get(k),
                    v_exp,
                    f"Mixed-N leakage corrupted primary N=200 macro {k}: got {macros.get(k)!r}, expected {v_exp!r}",
                )

            # 2. ZERO mixed-N drift across ALL primary N=200 table data rows and N=200 Holm families!
            for fam, expected_map in self.v1_manifest["holm_bonferroni_families"].items():
                self.assertEqual(man["holm_bonferroni_families"][fam], expected_map)
            for tname in ("tab_c1_layers.tex", "tab_c2_channel.tex", "tab_c3a_ple.tex", "tab_c3b_spikes.tex"):
                got_rows = _extract_table_data_rows((out_dir / "tables" / tname).read_text(encoding="utf-8"))
                exp_rows = _extract_table_data_rows(self.v1_tables[tname])
                self.assertEqual(got_rows, exp_rows, f"Primary N=200 table rows drifted in {tname}")

            # 3. Exact N=500 & held-out N=300 macros and dynamic captions
            self.assertEqual(macros["valGsmNfiveHundredBaseAcc"], r"73.4\%")
            self.assertEqual(macros["valGsmNthreeHundredBaseAcc"], r"60.0\%")
            self.assertEqual(macros["valGsmNfiveHundredDnZltAcc"], r"90.4\%")
            self.assertEqual(macros["valGsmNthreeHundredDnZltAcc"], r"90.0\%")
            self.assertEqual(macros["valGsmNfiveHundredDnPregateAcc"], r"80.2\%")
            self.assertEqual(macros["valGsmNthreeHundredDnPregateAcc"], r"70.0\%")
            self.assertEqual(macros["valGsmNfiveHundredDnVsPregateDelta"], "+10.2")
            self.assertEqual(macros["valGsmNthreeHundredDnVsPregateDelta"], "+20.0")
            self.assertEqual(macros["valGsmNfiveHundredPleMeanAcc"], r"65.0\%")
            self.assertEqual(macros["valGsmNthreeHundredPleMeanAcc"], r"50.0\%")
            self.assertEqual(macros["valGsmNfiveHundredPleMeanDelta"], "-8.4")
            self.assertEqual(macros["valGsmNthreeHundredPleMeanDelta"], "-10.0")
            self.assertIn("gsm8k_n500", man["holm_bonferroni_families"])
            self.assertIn("gsm8k_n300", man["holm_bonferroni_families"])
            self.assertIn("n500_replication", man)

            c2_tex = (out_dir / "tables" / "tab_c2_channel.tex").read_text(encoding="utf-8")
            self.assertNotIn("N=500 expansion queued", c2_tex)
            self.assertIn("Conditionally expanded GSM8K $N=500$", c2_tex)
            self.assertIn("held-out $N=300$", c2_tex)
            self.assertTrue(c2_tex.isascii())

            c3a_tex = (out_dir / "tables" / "tab_c3a_ple.tex").read_text(encoding="utf-8")
            self.assertIn("Conditionally expanded GSM8K $N=500$", c3a_tex)
            self.assertTrue(c3a_tex.isascii())

    def test_optional_l31_rand5pct_and_qwen35_4b_bf16_end_to_end(self) -> None:
        synth = copy.deepcopy(self.live_kg)
        # Add qsa_L31_drop_rand5pct to both qwen4_c1 and qwen4_arc
        c1_arms = synth["sections"]["qwen4_c1"]["arms"]
        c1_top = c1_arms["qsa_L31_drop_top5pct"]
        c1_rand = copy.deepcopy(c1_top)
        rand_gsm_recs = [{"idx": i, "gold": "1", "pred": "1" if i < 185 else "0", "ok": i < 185} for i in range(200)]
        c1_rand["config"] = {"qsa_drop_rand_frac": 0.05, "qsa_gate_layers": [31], "seed": 20261214}
        c1_rand["gsm8k"] = _make_gsm_entry(rand_gsm_recs)
        c1_rand["vs_baseline"] = ga.pair_records_slice(synth["qwen4_baseline"]["gsm8k"]["records"], rand_gsm_recs, 0, 200)
        c1_arms["qsa_L31_drop_rand5pct"] = c1_rand
        synth["sections"]["qwen4_c1"]["head_to_head"]["qsa_L31_drop_top5pct_vs_qsa_L31_drop_rand5pct"] = (
            ga.pair_records_slice(rand_gsm_recs, c1_top["gsm8k"]["records"], 0, 200)
        )

        arc_arms = synth["sections"]["qwen4_arc"]["arms"]
        arc_top = arc_arms["qsa_L31_drop_top5pct"]
        arc_rand = copy.deepcopy(arc_top)
        rand_arc_recs = [{"idx": i, "ok": i < 182} for i in range(200)]
        arc_rand["config"] = {"qsa_drop_rand_frac": 0.05, "qsa_gate_layers": [31], "seed": 20261214}
        arc_rand["arc"] = _make_gsm_entry(rand_arc_recs)
        arc_rand["vs_baseline"] = ga.pair_records_slice(arc_arms["baseline"]["arc"]["records"], rand_arc_recs, 0, 200)
        arc_arms["qsa_L31_drop_rand5pct"] = arc_rand
        synth["sections"]["qwen4_arc"]["head_to_head"]["qsa_L31_drop_top5pct_vs_qsa_L31_drop_rand5pct"] = (
            ga.pair_records_slice(rand_arc_recs, arc_top["arc"]["records"], 0, 200)
        )

        # Add full synthetic qwen35_4b_bf16 section
        synth["sections"]["qwen35_4b_bf16"] = _make_synthetic_qwen35_section()

        with tempfile.TemporaryDirectory() as td:
            synth_path = Path(td) / "synth_opt1.json"
            out_dir = Path(td) / "paper_out"
            synth_path.write_text(json.dumps(synth), encoding="utf-8")
            ga.main(["--strict", "--killgate-json", str(synth_path), "--out-dir", str(out_dir)])

            man = json.loads((out_dir / "generated" / "artifact_manifest.json").read_text(encoding="utf-8"))
            macros = _parse_metrics_tex(out_dir / "generated" / "metrics.tex")
            self.assertEqual(man["pending_macros_count"], 0)

            # L31 rand-5% wiring checks
            self.assertEqual(len(man["holm_bonferroni_families"]["arc_c1"]), 12)
            self.assertIn("vs_base:qsa_L31_drop_rand5pct", man["holm_bonferroni_families"]["arc_c1"])
            self.assertIn("h2h:qsa_L31_drop_top5pct_vs_qsa_L31_drop_rand5pct", man["holm_bonferroni_families"]["arc_c1"])
            self.assertEqual(len(man["holm_bonferroni_families"]["c1_gsm8k"]), 16)

            c1_tex = (out_dir / "tables" / "tab_c1_layers.tex").read_text(encoding="utf-8")
            self.assertIn(r"QSA L31 drop rand-$5\%$", c1_tex)
            self.assertNotIn("lacks a matched random", c1_tex)
            self.assertTrue(c1_tex.isascii())
            self.assertEqual(macros["valGsmQthreeOneDropRandAcc"], r"92.5\%")
            self.assertEqual(macros["valGsmLthreeOneTopVsRandDelta"], "-21.5")
            self.assertEqual(macros["valArcQthreeOneDropRandAcc"], r"91.0\%")
            self.assertIn("valArcLthreeOneTopVsRandDelta", macros)

            # Qwen3.5-4B-bf16 wiring checks
            self.assertIn("tab_c4_qwen35.tex", man["tables"])
            self.assertIn("fig6_qwen35_replication", man["figures"])
            self.assertIn("qwen35_gsm8k", man["holm_bonferroni_families"])
            self.assertIn("qwen35_arc", man["holm_bonferroni_families"])
            self.assertIn("h2h:skip_attn_quiet_1_vs_open_1", man["holm_bonferroni_families"]["qwen35_gsm8k"])
            self.assertIn("h2h:skip_dn_quiet_1_vs_open_1", man["holm_bonferroni_families"]["qwen35_gsm8k"])

            c4_tex = (out_dir / "tables" / "tab_c4_qwen35.tex").read_text(encoding="utf-8")
            self.assertTrue(c4_tex.isascii())
            self.assertIn(r"\label{tab:c4_qwen35}", c4_tex)
            self.assertIn("Qwen3.5-4B-bf16", c4_tex)

            for ext in ("svg", "pdf", "png"):
                fpath = out_dir / "figures" / f"fig6_qwen35_replication.{ext}"
                self.assertTrue(fpath.is_file(), f"Missing {fpath}")
                self.assertGreater(fpath.stat().st_size, 500)

            self.assertEqual(macros["valQthreeFiveNumLayers"], "32")
            self.assertEqual(macros["valQthreeFiveGsmBaseAcc"], r"85.0\%")
            self.assertEqual(macros["valQthreeFiveArcBaseAcc"], r"84.0\%")
            self.assertIn("valQthreeFiveAttnQuietOneVsOpenOneGsmDelta", macros)
            self.assertIn("valQthreeFiveDnQuietOneVsOpenOneGsmDelta", macros)
            self.assertIn("valRhoQthreeFiveAttnGateEng", macros)
            self.assertIn("valRhoQthreeFiveDnGateEng", macros)

    def test_partial_optional_states_remain_strict_and_crash_free(self) -> None:
        # Partial state: baseline + dn_z_lt_01 at N=500 (dn_pregate still at N=200),
        # qsa_L31_drop_rand5pct only in c1 (not arc), qwen35 without dn_all_layers_ppl_sweep
        synth = copy.deepcopy(self.live_kg)
        base_500 = _extend_records(synth["qwen4_baseline"]["gsm8k"]["records"], 300, 270)
        zlt_500 = _extend_records(synth["sections"]["qwen4_c2"]["arms"]["dn_z_lt_01"]["gsm8k"]["records"], 300, 260)
        synth["qwen4_baseline"]["gsm8k"] = _make_gsm_entry(base_500)
        synth["sections"]["qwen4_c2"]["arms"]["dn_z_lt_01"]["gsm8k"] = _make_gsm_entry(zlt_500)
        synth["sections"]["qwen4_c2"]["arms"]["dn_z_lt_01"]["vs_baseline"] = ga.pair_records_slice(base_500, zlt_500, 0, 500)

        c1_rand = copy.deepcopy(synth["sections"]["qwen4_c1"]["arms"]["qsa_L31_drop_top5pct"])
        synth["sections"]["qwen4_c1"]["arms"]["qsa_L31_drop_rand5pct"] = c1_rand

        q35_part = _make_synthetic_qwen35_section()
        del q35_part["dn_all_layers_ppl_sweep"]
        q35_part["selected_extreme_layers"]["quiet_attn_layers"] = [3]
        q35_part["selected_extreme_layers"]["open_attn_layers"] = [31]
        synth["sections"]["qwen35"] = q35_part

        with tempfile.TemporaryDirectory() as td:
            synth_path = Path(td) / "synth_partial.json"
            out_dir = Path(td) / "paper_out"
            synth_path.write_text(json.dumps(synth), encoding="utf-8")
            ga.main(["--strict", "--killgate-json", str(synth_path), "--out-dir", str(out_dir)])
            man = json.loads((out_dir / "generated" / "artifact_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["pending_macros_count"], 0)
            self.assertIn("tab_c4_qwen35.tex", man["tables"])
            self.assertTrue((out_dir / "figures" / "fig6_qwen35_replication.pdf").is_file())
            for tf in (out_dir / "tables").glob("*.tex"):
                self.assertNotIn("Pending", tf.read_text(encoding="utf-8"), f"Pending leaked into {tf.name}")

    def test_in_progress_crashes_reversed_idx_missing_h2h_and_arc_only_rand5pct(self) -> None:
        # 1. Reversed idx order at BOTH N=200 & N=500 + missing head_to_head reconstructs cleanly
        s_rev = copy.deepcopy(self.live_kg)
        s_rev["qwen4_baseline"]["gsm8k"]["records"] = list(
            reversed(_extend_records(s_rev["qwen4_baseline"]["gsm8k"]["records"], 300, 210))
        )
        s_rev["qwen4_baseline"]["gsm8k"]["total"] = 500
        s_rev["sections"]["qwen4_c2"]["arms"]["dn_z_lt_01"]["gsm8k"]["records"] = list(
            reversed(_extend_records(s_rev["sections"]["qwen4_c2"]["arms"]["dn_z_lt_01"]["gsm8k"]["records"], 300, 240))
        )
        s_rev["sections"]["qwen4_c2"]["arms"]["dn_z_lt_01"]["gsm8k"]["total"] = 500
        # Also reverse a pure N=200 arm to confirm canonicalization even when len == 200
        s_rev["sections"]["qwen4_c2"]["arms"]["dn_rand_matched"]["gsm8k"]["records"] = list(
            reversed(s_rev["sections"]["qwen4_c2"]["arms"]["dn_rand_matched"]["gsm8k"]["records"])
        )
        s_rev["sections"]["qwen4_c2"]["head_to_head"] = {}
        p_rev = ga.build_primary_n200_view(s_rev)
        self.assertEqual([r["idx"] for r in p_rev["qwen4_baseline"]["gsm8k"]["records"]], list(range(200)))
        self.assertEqual(
            [r["idx"] for r in p_rev["sections"]["qwen4_c2"]["arms"]["dn_rand_matched"]["gsm8k"]["records"]],
            list(range(200)),
        )
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "rev.json"
            od = Path(td) / "out"
            sp.write_text(json.dumps(s_rev), encoding="utf-8")
            ga.main(["--strict", "--killgate-json", str(sp), "--out-dir", str(od)])
            man = json.loads((od / "generated" / "artifact_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["pending_macros_count"], 0)
            macros = _parse_metrics_tex(od / "generated" / "metrics.tex")
            for k, v_exp in self.v1_macros.items():
                self.assertEqual(macros.get(k), v_exp, f"Drifted macro {k} under reversed idx + missing h2h")

        # 2. Crashed in_progress qsa_L31_drop_rand5pct (50 items, no vs_baseline) + crashed baseline-only qwen35
        s_prog = copy.deepcopy(self.live_kg)
        c1_prog = copy.deepcopy(s_prog["sections"]["qwen4_c1"]["arms"]["qsa_L31_drop_top5pct"])
        c1_prog["status"] = "in_progress"
        c1_prog.pop("vs_baseline", None)
        c1_prog["gsm8k"]["records"] = c1_prog["gsm8k"]["records"][:50]
        c1_prog["gsm8k"]["total"] = 50
        c1_prog["gsm8k"]["complete"] = False
        s_prog["sections"]["qwen4_c1"]["arms"]["qsa_L31_drop_rand5pct"] = c1_prog
        s_prog["sections"]["qwen35_4b_bf16"] = {
            "model_id": "mlx-community/Qwen3.5-4B-bf16",
            "arms": {
                "baseline": {
                    "status": "in_progress",
                    "gsm8k": {"total": 50, "complete": False, "records": []},
                }
            },
        }
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "prog.json"
            od = Path(td) / "out"
            sp.write_text(json.dumps(s_prog), encoding="utf-8")
            ga.main(["--strict", "--killgate-json", str(sp), "--out-dir", str(od)])
            man = json.loads((od / "generated" / "artifact_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(man["pending_macros_count"], 0)
            self.assertEqual(man["total_macros"], 500)
            self.assertNotIn("tab_c4_qwen35.tex", man["tables"])
            c1_tex = (od / "tables" / "tab_c1_layers.tex").read_text(encoding="utf-8")
            self.assertNotIn("Pending", c1_tex)
            self.assertIn("lacks a matched random", c1_tex)

        # 3. qsa_L31_drop_rand5pct completed ONLY in qwen4_arc (not yet in qwen4_c1): 0 Pending in all tables
        s_arc_only = copy.deepcopy(self.live_kg)
        s_arc_only["sections"]["qwen4_arc"]["arms"]["qsa_L31_drop_rand5pct"] = copy.deepcopy(
            s_arc_only["sections"]["qwen4_arc"]["arms"]["qsa_L31_drop_top5pct"]
        )
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "arc_only.json"
            od = Path(td) / "out"
            sp.write_text(json.dumps(s_arc_only), encoding="utf-8")
            ga.main(["--strict", "--killgate-json", str(sp), "--out-dir", str(od)])
            for tf in (od / "tables").glob("*.tex"):
                self.assertNotIn("Pending", tf.read_text(encoding="utf-8"), f"Pending leaked into {tf.name}")


if __name__ == "__main__":
    unittest.main()
