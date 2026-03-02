# /retrospective — Document Experiment Learnings

Analyze a completed training run and create a structured retrospective document.

## Usage
`/retrospective [run_dir]`

## Instructions

1. **Load knowledge context** — Read:
   - `docs/knowledge/tensorboard.md`
   - `docs/knowledge/lightning.md`
   - `docs/knowledge/hydra.md`
   - `docs/knowledge/common_issues.md`

2. **Gather metric data** — Use saved TSV if available, otherwise extract fresh:

   First, check for an existing TSV snapshot:
   ```bash
   ls -t <logdir>/metrics_*.tsv 2>/dev/null | head -1
   ```

   - **If TSV exists**: Read it directly. The TSV header comments contain summary stats.
     No need to re-extract from TensorBoard — the snapshot is the source of truth for
     completed experiments.
   - **If no TSV**: Extract and save one:
     ```bash
     python scripts/tb_extract.py <logdir> --save-tsv
     ```

3. **Read Hydra config** — Essential for understanding what was run:
   - `.hydra/overrides.yaml` — What was changed from defaults (most important)
   - `.hydra/config.yaml` — Full resolved config
   - The project's `configs/` directory — to understand the baseline config structure

   From the config, extract:
   - Model architecture and size
   - Optimizer and LR schedule
   - Batch size, accumulation, effective batch size
   - Data configuration
   - Regularization settings (dropout, weight decay, etc.)
   - Callbacks configured (early stopping, checkpointing, etc.)
   - Any custom overrides

4. **Review conversation history** — Look back through the current chat session for:
   - Any `/check` outputs for this run (health checks, warnings, recommendations)
   - Debugging discussions, config changes, or observations the user made
   - Decisions made during the experiment (why they changed LR, stopped early, etc.)

   This conversation context is valuable — it captures the *reasoning* behind decisions
   that metrics alone cannot show. Incorporate relevant discussion points into the
   retrospective.

5. **Ask the user** these questions (use AskUserQuestion or just ask in chat):
   - What was the **hypothesis** for this experiment?
   - What was the **outcome**? (success / partial success / failure)
   - Any **surprises** or unexpected observations?
   - What **name** should this retrospective have? (used in filename)

6. **Generate the retrospective** markdown with this structure:

   ```markdown
   # Retrospective: <name>
   **Date**: YYYY-MM-DD
   **Run directory**: <path>
   **Metrics snapshot**: <path to TSV>
   **Outcome**: success / partial / failure

   ## Hypothesis
   <user's hypothesis>

   ## Config Summary
   Key Hydra overrides (what changed from baseline):
   ```yaml
   # from .hydra/overrides.yaml
   model.lr: 0.001
   model.hidden_size: 512
   trainer.max_epochs: 100
   ```

   Full config highlights:
   - Model: <architecture, size, key params>
   - Optimizer: <type, LR, schedule>
   - Data: <dataset, batch size, augmentation>
   - Regularization: <dropout, weight decay, etc.>
   - Callbacks: <early stopping config, checkpoint config>

   ## Results
   ### Final Metrics
   | Metric | Value |
   |--------|-------|
   | train/loss | ... |
   | val/loss | ... |

   ### Training Dynamics
   - Convergence behavior (how fast, any plateaus)
   - Overfitting analysis (train vs val gap)
   - Notable events (spikes, NaN, etc.)
   - Early stopping triggered? At which epoch?

   ## Analysis
   ### What Worked
   - ...

   ### What Didn't Work
   - ...

   ### Surprises
   <user's observations>

   ### Session Notes
   Key points from debugging/discussion during this experiment:
   - ...

   ## Key Learnings
   1. ...
   2. ...

   ## Suggested Follow-ups
   Proposed Hydra overrides for next experiments:
   - [ ] `model.lr=0.0005` — try lower LR since ...
   - [ ] `model.hidden_size=1024` — increase capacity because ...
   - [ ] `trainer.gradient_clip_val=0.5` — tighter clipping to address ...
   ```

7. **Save the file** to `docs/retrospectives/YYYY-MM-DD_<name>.md`
   - Use today's date
   - Slugify the name (lowercase, hyphens, no spaces)

8. **Confirm** with the user and show a brief summary of what was documented.
