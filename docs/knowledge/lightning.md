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

## Callbacks

Callbacks hook into the training lifecycle. They are the primary way to add custom behavior without modifying the LightningModule.

### Built-in Callbacks

| Callback | Purpose | Key Args |
|----------|---------|----------|
| `ModelCheckpoint` | Save model weights | `monitor`, `mode`, `save_top_k`, `every_n_epochs` |
| `EarlyStopping` | Stop when metric stops improving | `monitor`, `patience`, `mode`, `min_delta` |
| `LearningRateMonitor` | Log LR to TensorBoard | `logging_interval` ("step" or "epoch") |
| `GradientAccumulationScheduler` | Change accumulation during training | `scheduling` dict |
| `StochasticWeightAveraging` | SWA for better generalization | `swa_lrs`, `swa_epoch_start` |
| `RichProgressBar` | Better progress display | — |
| `Timer` | Track training time | `duration`, `interval` |
| `DeviceStatsMonitor` | Log GPU/CPU stats | — |
| `BatchSizeFinder` | Auto-find max batch size | `mode` ("power" or "binsearch") |
| `LearningRateFinder` | Auto-find optimal LR | `min_lr`, `max_lr`, `num_training` |

### ModelCheckpoint Patterns

```python
# Save best by validation loss
ModelCheckpoint(
    monitor="val/loss",
    mode="min",
    save_top_k=3,
    filename="epoch={epoch}-val_loss={val/loss:.4f}",
)

# Save every N epochs (for long runs)
ModelCheckpoint(
    every_n_epochs=10,
    save_top_k=-1,  # keep all
)

# Save last checkpoint (for resume)
ModelCheckpoint(
    save_last=True,  # always saves last.ckpt
)
```

### EarlyStopping Patterns

```python
# Stop if val loss doesn't improve for 10 epochs
EarlyStopping(
    monitor="val/loss",
    patience=10,
    mode="min",
    min_delta=0.001,   # minimum change to count as improvement
    verbose=True,
)
```

### LearningRateMonitor

```python
# Log LR every step (useful for warmup/cosine schedules)
LearningRateMonitor(logging_interval="step")
```

This logs as `lr-<optimizer_name>` tag in TensorBoard (e.g., `lr-Adam`, `lr-SGD`).

### Custom Callbacks

```python
class CustomCallback(pl.Callback):
    """Available hooks (in execution order per batch):"""

    def on_train_start(self, trainer, pl_module):
        """Called at the very beginning of training."""

    def on_train_epoch_start(self, trainer, pl_module):
        """Called at the start of each training epoch."""

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        """Called before each training batch."""

    def on_before_backward(self, trainer, pl_module, loss):
        """Called before loss.backward(). Good for logging loss."""

    def on_after_backward(self, trainer, pl_module):
        """Called after loss.backward(). Good for gradient inspection."""

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        """Called before optimizer.step(). Good for gradient clipping/logging."""

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        """Called after each training batch."""

    def on_train_epoch_end(self, trainer, pl_module):
        """Called at the end of each training epoch."""

    def on_validation_start(self, trainer, pl_module):
        """Called at the start of validation."""

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        """Called after each validation batch."""

    def on_validation_end(self, trainer, pl_module):
        """Called at the end of validation."""

    def on_train_end(self, trainer, pl_module):
        """Called at the very end of training."""

    def on_exception(self, trainer, pl_module, exception):
        """Called when an exception occurs."""
```

### Useful Custom Callback Patterns

**Gradient norm logging:**
```python
class GradNormCallback(pl.Callback):
    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        grad_norm = torch.nn.utils.clip_grad_norm_(pl_module.parameters(), float("inf"))
        pl_module.log("train/grad_norm", grad_norm)
```

**NaN detection (stop early):**
```python
class NaNDetector(pl.Callback):
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loss = outputs["loss"] if isinstance(outputs, dict) else outputs
        if torch.isnan(loss) or torch.isinf(loss):
            trainer.should_stop = True
            print(f"NaN/Inf detected at step {trainer.global_step}, stopping.")
```

**Epoch timing:**
```python
class EpochTimer(pl.Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        self._start = time.time()

    def on_train_epoch_end(self, trainer, pl_module):
        elapsed = time.time() - self._start
        pl_module.log("train/epoch_time_sec", elapsed)
```

### Callback Ordering

Callbacks execute in the order they're passed to Trainer:
```python
Trainer(callbacks=[
    LearningRateMonitor(),    # runs first
    ModelCheckpoint(...),      # runs second
    EarlyStopping(...),        # runs third
])
```

For `ModelCheckpoint` + `EarlyStopping`: put checkpoint first so the best model is saved before stopping is checked.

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
- **Callback not firing**: Verify hook name matches exactly, check callback is in `Trainer(callbacks=[...])`
- **Checkpoint too large**: Use `save_weights_only=True` in `ModelCheckpoint` to skip optimizer state

## Version Directories

`lightning_logs/version_0/`, `version_1/`, etc. Each contains:
```
version_X/
  hparams.yaml
  events.out.tfevents.*    # TensorBoard logs
  checkpoints/
    epoch=N-step=M.ckpt
```
