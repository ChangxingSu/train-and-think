# Hydra Knowledge Base

## Config Structure

Hydra configs typically live in a `configs/` directory:
```
configs/
  config.yaml          # Main config (defaults list)
  model/
    transformer.yaml
    cnn.yaml
  data/
    dataset_a.yaml
  trainer/
    default.yaml
```

## Key Concepts

- **Defaults list** — Composes config from multiple files. Order matters (last wins).
- **Override syntax** — `python train.py model.lr=0.001 trainer.max_epochs=100`
- **Multirun** — `python train.py -m model.lr=0.001,0.01,0.1` runs all combinations
- **Sweep** — Use with Optuna sweeper for hyperparameter search

## Runtime Output

Hydra creates an output directory per run:
```
outputs/YYYY-MM-DD/HH-MM-SS/
  .hydra/
    config.yaml       # Resolved config (all interpolations expanded)
    overrides.yaml     # CLI overrides used
    hydra.yaml         # Hydra's own config
  train.log            # Captured stdout/stderr
```

For multirun: `multirun/YYYY-MM-DD/HH-MM-SS/<job_num>/`

## Reading Configs for Analysis

To understand an experiment, read these files in order:
1. `.hydra/overrides.yaml` — What was different from defaults
2. `.hydra/config.yaml` — Full resolved config
3. Check `hydra.yaml` for sweep or multirun settings

## Common Patterns

- Use `${...}` for interpolation: `save_dir: ${hydra:runtime.cwd}/checkpoints`
- Use `???` for required values (will error if not provided)
- Use `_target_` for instantiation: `_target_: torch.optim.Adam`

## Common Issues

- **Config not found**: Check the config search path and `@hydra.main(config_path=..., config_name=...)`
- **Override errors**: Must use `+key=val` for new keys, `~key` to remove, `++key=val` to force
- **Working directory**: Hydra changes cwd by default. Use `hydra.job.chdir=False` to disable (Hydra 1.2+)
