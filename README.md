# When Closed Gates Matter Most (Gate Inversion in Qwen4 and Qwen3.5)

Reproduction bundle for *When Closed Gates Matter Most: Selectivity and Normalization Mechanisms of Gate Inversion in Qwen4 and Qwen3.5* (Daniel Benisti, December 2026).

## Contents

- `src/qwen4_p3_killgate.py` — Reversible hook-based causal kill-gate harness for `Qwen4-35B-A3B` and `Qwen3.5`.
- `results/*.json` — Complete archived experimental outputs (`all_metrics_finite: true`, `0` per-token mask mismatches, bit-exact pre-extension backup `qwen4_p3_killgate.v1_n200_backup.json`).
- `paper/scripts/generate_artifacts.py` — Zero-hand-typed generator producing `paper/generated/metrics.tex` (841 macros), `paper/tables/*.tex` (7 tables), and `paper/figures/*.{pdf,svg,png}` (6 figures).
- `paper/scripts/compile_pdf.py` — Preview PDF compiler.
- `paper/paper.tex`, `paper/references.bib`, `paper/overleaf_upload.zip`, `paper/paper.pdf` — Manuscript source, Overleaf bundle (16 files), and Overleaf `pdflatex`-compiled 19-page PDF (`0` errors, `0` warnings).
- `tests/test_qwen4_p3_killgate.py`, `tests/test_generate_artifacts.py` — Unit test suites.
- `SHA256SUMS.txt` — Integrity manifest for every file in this bundle.

## Reproducing Tables, Figures, and Macros (CPU-only)

```bash
python paper/scripts/generate_artifacts.py --strict
python -m unittest tests/test_generate_artifacts.py -q
```

## Notes

- No model weights are included; checkpoints are fetched via Hugging Face (`mlx-community/Qwen4-35B-A3B-4bit-text` and `mlx-community/Qwen3.5-4B-bf16`, SHA `491fdc7c087b`).
- Optional `mlx-community/Qwen3.5-35B-A3B-4bit` (`19.016 GiB`) is deferred due to local disk headroom.
- Absolute local path strings in copied metadata fields of `results/qwen4_combined_stack.json` are redacted to `<LOCAL_PATH_REDACTED>` (all numerical metrics remain untouched).
- **License:** Apache-2.0 for code; `CC-BY-4.0` for manuscript (`paper/paper.tex`, `paper/paper.pdf`, `paper/figures/`) and archived result datasets (`results/*.json`). See `LICENSE`.
