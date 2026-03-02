# TensorBoard Knowledge Base

## Event File Structure

TensorBoard stores data in `events.out.tfevents.*` files. Each file contains serialized protocol buffers with:

- **Scalars** — Time-series metrics (loss, accuracy, lr)
- **Images** — Visualizations (optional)
- **Histograms** — Weight/gradient distributions (optional)
- **Text** — String data (optional)
- **HParams** — Hyperparameter values (optional)

## Using `tb_extract.py`

Our extraction script (`scripts/tb_extract.py`) reads event files and outputs JSON:

```bash
# Full extraction
python scripts/tb_extract.py /path/to/lightning_logs/version_0/

# Last 50 data points only
python scripts/tb_extract.py /path/to/logs --last 50

# Specific tags
python scripts/tb_extract.py /path/to/logs --tags train/loss,val/loss

# Summary only (no raw data)
python scripts/tb_extract.py /path/to/logs --summary-only
```

## Output Format

```json
{
  "logdir": "/absolute/path",
  "event_files": ["..."],
  "summary": {
    "train/loss": {
      "first": 2.3, "last": 0.5,
      "min": 0.4, "max": 2.3,
      "mean": 1.1, "num_points": 500,
      "change_pct": -78.26
    }
  },
  "tags": {
    "train/loss": {
      "steps": [0, 100, ...],
      "values": [2.3, 1.8, ...],
      "wall_times": [...]
    }
  }
}
```

## Interpreting Metrics

### Key Fields in Summary
- **change_pct** — Percentage change from early to late training. Negative = decreasing (good for loss).
- **nan_count / inf_count** — If present, indicates numerical issues.
- **num_points** — How many data points were logged. Low count may mean logging is too infrequent.

### Common Metric Patterns
| Pattern | Interpretation |
|---------|---------------|
| Loss steadily decreasing | Healthy training |
| Loss plateau early | LR too low, or model capacity issue |
| Loss spikes then recovers | LR too high, or noisy data |
| Loss goes to NaN | Numerical instability — check precision, LR, gradient clipping |
| Train loss ↓ but val loss ↑ | Overfitting |
| Train loss ↓ and val loss ↓ | Good generalization |
| LR warmup visible | Expected if using warmup scheduler |

## Log Locations

Depending on setup, TensorBoard logs may be in:
- `lightning_logs/version_X/` — Lightning default
- `outputs/YYYY-MM-DD/HH-MM-SS/` — Hydra default output
- `logs/` or `tb_logs/` — Custom locations
- `wandb/` — If using W&B with TB sync
