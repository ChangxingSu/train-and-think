# Common Training Issues & Solutions

## Loss Issues

### Loss Not Decreasing
- **Learning rate too low** — Try 3x-10x higher. Check if scheduler is reducing too aggressively.
- **Learning rate too high** — Loss oscillates or diverges. Try 3x-10x lower.
- **Bug in training_step** — Verify loss is returned. Check loss function inputs (logits vs probabilities, shape mismatches).
- **Data issue** — Inspect a batch manually. Check normalization, labels, data leakage.
- **Wrong optimizer** — Try Adam/AdamW as baseline before SGD.

### Loss Goes to NaN/Inf
- **Gradient explosion** — Add `gradient_clip_val=1.0` (or lower).
- **Learning rate too high** — Reduce by 10x.
- **Numerical instability** — Switch from fp16 to bf16 or fp32. Check for `log(0)` or division by zero.
- **Bad data** — NaN values in input data propagate. Add data validation.
- **Loss function mismatch** — CrossEntropyLoss expects raw logits, not softmax output.

### Loss Spikes
- **Learning rate schedule** — Warmup restart can cause temporary spikes (expected).
- **Bad batch** — Outlier data points. Check data quality.
- **Gradient accumulation boundary** — Effective step size changes at accumulation boundaries.

## Overfitting

### Symptoms
- Train loss continues decreasing
- Val loss increases or plateaus while train loss drops
- Large gap between train and val metrics

### Solutions
- **More data** — Data augmentation, synthetic data
- **Regularization** — Dropout, weight decay, label smoothing
- **Smaller model** — Reduce parameters, layers, hidden size
- **Early stopping** — `EarlyStopping(monitor="val/loss", patience=10)`
- **Reduce training time** — Fewer epochs

## Underfitting

### Symptoms
- Both train and val loss are high
- Loss plateaus early
- Model outputs near-constant predictions

### Solutions
- **Larger model** — More parameters, layers, hidden size
- **Higher learning rate** — Model isn't learning fast enough
- **Longer training** — More epochs
- **Better architecture** — Task may need different approach
- **Check data pipeline** — Data might not contain the signal

## Speed Issues

### Training Too Slow
- **DataLoader workers** — Set `num_workers=4-8`, `persistent_workers=True`
- **Mixed precision** — Use `precision="16-mixed"` or `"bf16-mixed"`
- **Batch size** — Increase if GPU memory allows
- **Profiling** — Use `Trainer(profiler="simple")` to find bottleneck
- **Data on slow disk** — Move data to SSD or local storage
- **Unnecessary operations** — Remove debug logging, redundant computations in forward pass

### GPU Underutilized
- **CPU bottleneck** — DataLoader is too slow. More workers, prefetching.
- **Small batch size** — GPU isn't saturated. Increase batch or use gradient accumulation.
- **Too much CPU computation** — Move preprocessing to GPU or do it offline.

## Memory Issues

### OOM (Out of Memory)
- **Reduce batch size** — Most direct fix
- **Gradient accumulation** — Same effective batch size with less memory
- **Mixed precision** — Half the memory for activations
- **Gradient checkpointing** — Trade compute for memory
- **Reduce model size** — Fewer layers/parameters
- **Clear cache** — `torch.cuda.empty_cache()` between phases

## Reproducibility

### Results Differ Between Runs
- Set random seeds: `pl.seed_everything(42, workers=True)`
- Use `Trainer(deterministic=True)`
- Note: Some operations are non-deterministic on GPU (e.g., atomicAdd)
- Pin data loader: `DataLoader(pin_memory=True)`
