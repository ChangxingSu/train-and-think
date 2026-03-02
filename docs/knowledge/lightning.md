# PyTorch Lightning Knowledge Base

## Core Abstractions

- **LightningModule** — Model + training/validation/test logic
- **LightningDataModule** — Data loading + preprocessing
- **Trainer** — Training loop, hardware, logging, callbacks
- **Callback** — Hooks into training lifecycle

## Key Trainer Flags

| Flag | Purpose | Debugging Value |
|------|---------|-----------------|
| `max_epochs` | Training duration | Check if training ran to completion |
| `accelerator` | Device (gpu/cpu/tpu) | Verify hardware usage |
| `devices` | Number of GPUs | Multi-GPU issues |
| `precision` | 16/32/bf16-mixed | Numerical stability |
| `gradient_clip_val` | Gradient clipping | Prevents explosion |
| `accumulate_grad_batches` | Effective batch size multiplier | Memory vs batch size tradeoff |
| `val_check_interval` | Validation frequency | How often metrics are logged |
| `log_every_n_steps` | Logging frequency | Metric resolution |
| `detect_anomaly` | Anomaly detection | NaN debugging (slow) |
| `deterministic` | Reproducibility | Set True for debugging |

## Logging

Lightning auto-logs to TensorBoard by default:
```python
self.log("train/loss", loss)                    # Scalar
self.log("val/acc", acc, prog_bar=True)          # Shows in progress bar
self.log_dict({"val/loss": loss, "val/acc": acc}) # Multiple at once
```

Metric naming convention: `{phase}/{metric_name}` (e.g., `train/loss`, `val/accuracy`)

## Checkpoint Structure

Default: `lightning_logs/version_X/checkpoints/epoch=N-step=M.ckpt`

Contains:
- Model state dict
- Optimizer state
- Trainer state (epoch, global_step)
- Hyperparameters (if `save_hyperparameters()` called)

## Common Issues

- **OOM on validation**: Set `trainer.inference_mode = True`, reduce val batch size
- **Slow training**: Check `num_workers` in DataLoader, use `persistent_workers=True`
- **Loss not decreasing**: Check LR, check if `training_step` returns the loss
- **Metrics not logging**: Must call `self.log()` — returned values are NOT auto-logged
- **DDP issues**: Avoid `self.parameters()` in `training_step`, wrap manual sync with `self.all_gather`
- **Gradient accumulation math**: Effective batch = `batch_size * accumulate_grad_batches * num_devices`
- **Resume interrupted training**: `Trainer(ckpt_path="path/to/checkpoint.ckpt")`

## Version Directories

`lightning_logs/version_0/`, `version_1/`, etc. Each contains:
```
version_X/
  hparams.yaml
  events.out.tfevents.*    # TensorBoard logs
  checkpoints/
    epoch=N-step=M.ckpt
```
