# TensorBoard Knowledge Base

## Event File Structure

TensorBoard stores data in `events.out.tfevents.*` files. Each file contains serialized protocol buffers with:

- **Scalars** — Time-series metrics (loss, accuracy, lr)
- **Images** — Visualizations (optional)
- **Histograms** — Weight/gradient distributions (optional)
- **Text** — String data (optional)
- **HParams** — Hyperparameter values (optional)

## Using `tb_extract.py`

The script auto-discovers ALL logged metrics. Different projects use different tag names — the script handles this by extracting everything and letting Claude reason about what each metric means.

### Workflow: Always Discover First

```bash
# Step 1: Discover what tags exist (do this FIRST for any new project)
python scripts/tb_extract.py /path/to/logs --discover

# Step 2: Extract summary for all tags
python scripts/tb_extract.py /path/to/logs --summary-only

# Step 3: Extract specific tags you care about (with raw data)
python scripts/tb_extract.py /path/to/logs --tags train/loss,val/loss

# Step 4: Search for tags by pattern (regex, case-insensitive)
python scripts/tb_extract.py /path/to/logs --grep loss
python scripts/tb_extract.py /path/to/logs --grep "acc|accuracy|f1"
python scripts/tb_extract.py /path/to/logs --grep "lr|learning_rate"

# Combine: grep + last N + summary
python scripts/tb_extract.py /path/to/logs --grep loss --last 100 --summary-only
```

### Discovery Output

`--discover` returns all tag types and data point counts:
```json
{
  "logdir": "/absolute/path",
  "event_files_count": 3,
  "available_tags": {
    "scalars": {
      "train/loss": 500,
      "val/loss": 50,
      "train/accuracy": 500,
      "lr-Adam": 500,
      "custom_metric/perplexity": 500
    },
    "histograms": {"encoder.weight": 50},
    "images": {"predictions": 10}
  }
}
```

## Output Format

```json
{
  "logdir": "/absolute/path",
  "event_files": ["..."],
  "num_tags_extracted": 5,
  "all_tag_names": ["lr-Adam", "train/accuracy", "train/loss", "val/accuracy", "val/loss"],
  "summary": {
    "train/loss": {
      "total_count": 500,
      "valid_count": 490,
      "nan_count": 8,
      "inf_count": 2,
      "invalid_ratio": 0.02,
      "first": 2.3,
      "first_step_valid": 0,
      "last": 0.5,
      "last_step_valid": 49900,
      "min": 0.4,
      "max": 2.3,
      "mean": 1.1,
      "change_pct": -78.26,
      "early_avg": 2.1,
      "late_avg": 0.46,
      "tail_std": 0.02,
      "tail_cv": 0.043,
      "first_invalid_step": 4500,
      "last_invalid_step": 4520
    }
  },
  "tags": {
    "train/loss": {
      "steps": [0, 100, "..."],
      "values": [2.3, 1.8, "..."],
      "wall_times": ["..."]
    }
  }
}
```

## Interpreting Summary Fields

### Validity Fields (CRITICAL — check these first)
- **valid_count / total_count** — How many values are usable. If `valid_count << total_count`, statistics are unreliable.
- **nan_count** — Number of NaN values. ANY NaN is a problem worth investigating.
- **inf_count** — Number of Inf/-Inf values. Indicates overflow.
- **invalid_ratio** — Fraction of values that are NaN or Inf. >0.1 = significant, >0.5 = majority invalid.
- **warning** — `MAJORITY_INVALID` or `SIGNIFICANT_INVALID` if many bad values. `ALL_VALUES_INVALID` if no usable data.
- **first_invalid_step / last_invalid_step** — When invalid values appeared. Helps identify if it's an early issue or late divergence.

### Statistics Fields (computed on VALID values only)
- **first / last** — First and last VALID values (not just first/last logged). These may differ from the actual first/last if those were NaN.
- **min / max / mean** — Standard stats, computed only on valid values.
- **change_pct** — Percentage change from early 10% to late 10% of valid values. Negative = decreasing.
- **early_avg / late_avg** — The actual averages used for change_pct calculation.
- **tail_std** — Standard deviation of last 10% of valid values. Low = converged, high = still changing.
- **tail_cv** — Coefficient of variation (std/mean) of tail. Scale-independent stability measure.

### How to Read the Summary
1. Check `nan_count` and `inf_count` FIRST — if nonzero, investigate before trusting other stats
2. Compare `valid_count` to `total_count` — large gap means data quality issue
3. Look at `change_pct` for trend direction
4. Look at `tail_std` / `tail_cv` for convergence

## Common Metric Naming Patterns

Different projects use different conventions. Common patterns to `--grep` for:

| What | Possible Tag Names |
|------|-------------------|
| Loss | `loss`, `train/loss`, `train_loss`, `training/loss`, `Loss/train` |
| Validation loss | `val/loss`, `val_loss`, `valid/loss`, `validation/loss` |
| Learning rate | `lr`, `learning_rate`, `lr-Adam`, `lr-SGD`, `trainer/lr` |
| Accuracy | `acc`, `accuracy`, `train/acc`, `val/accuracy` |
| Gradient norm | `grad_norm`, `gradient_norm`, `grad_2.0_norm` |
| Epoch | `epoch`, `trainer/epoch` |

## Common Metric Patterns

| Pattern | Interpretation |
|---------|---------------|
| Loss steadily decreasing | Healthy training |
| Loss plateau early | LR too low, or model capacity issue |
| Loss spikes then recovers | LR too high, or noisy data |
| Loss goes to NaN | Numerical instability — check precision, LR, gradient clipping |
| Train loss ↓ but val loss ↑ | Overfitting |
| Train loss ↓ and val loss ↓ | Good generalization |
| LR warmup visible | Expected if using warmup scheduler |
| tail_cv < 0.01 | Well converged |
| tail_cv > 0.1 | Still unstable / not converged |

## Log Locations

Depending on setup, TensorBoard logs may be in:
- `lightning_logs/version_X/` — Lightning default
- `outputs/YYYY-MM-DD/HH-MM-SS/` — Hydra default output
- `logs/` or `tb_logs/` — Custom locations
- `wandb/` — If using W&B with TB sync
