# /check — Experiment Health Check

Inspect a training run's TensorBoard logs and Hydra config to report experiment health.

## Usage
`/check [run_dir]`

If `run_dir` is not provided, auto-detect by searching for the most recent `lightning_logs/version_*/` or `outputs/*/` directory.

## Instructions

1. **Load knowledge context** — Read these files for reference:
   - `docs/knowledge/tensorboard.md`
   - `docs/knowledge/lightning.md`
   - `docs/knowledge/hydra.md`
   - `docs/knowledge/common_issues.md`

2. **Locate the run directory** — Use the provided path or auto-detect:
   - Check `lightning_logs/` for latest version
   - Check `outputs/` for latest Hydra run
   - Check `logs/`, `tb_logs/` as fallbacks

3. **Extract TensorBoard metrics** — Run with `--save-tsv` to create a reusable snapshot:
   ```bash
   python scripts/tb_extract.py <logdir> --save-tsv --summary-only
   ```
   This saves a `metrics_YYYYMMDD_HHMMSS.tsv` in the logdir for later use by `/retrospective`.

   If you need raw data for deeper analysis:
   ```bash
   python scripts/tb_extract.py <logdir> --last 100
   ```

   If a recent `metrics_*.tsv` already exists in the logdir and the experiment hasn't been updated since, read the TSV directly instead of re-extracting.

4. **Read Hydra config** (if available):
   - `.hydra/overrides.yaml` — What was changed
   - `.hydra/config.yaml` — Full resolved config

5. **Analyze and report** with these checks:

   | Check | Condition | Severity |
   |-------|-----------|----------|
   | Loss decreasing | `change_pct < 0` for loss metrics | ERROR if not |
   | No NaN/Inf | `nan_count == 0` and `inf_count == 0` | ERROR if found |
   | Train/val gap | Compare train vs val loss | WARNING if gap > 2x |
   | Sufficient steps | `num_points > 100` | WARNING if low |
   | LR reasonable | LR in typical range | WARNING if unusual |
   | Gradient clipping | Check if configured | INFO |

6. **Output format**:
   ```
   ## Experiment Check: <run_dir>

   ### Config Summary
   - Model: ...
   - LR: ...
   - Batch size: ...
   - Epochs: .../...

   ### Metric Summary
   | Metric | First | Last | Min | Max | Trend |
   |--------|-------|------|-----|-----|-------|
   | train/loss | ... | ... | ... | ... | ↓ -78% |

   ### Health Checks
   - ✅ Loss is decreasing (-78%)
   - ⚠️ Train/val gap is widening (possible overfitting)
   - ❌ NaN detected in train/loss at step 4500

   ### Recommendations
   - ...
   ```
