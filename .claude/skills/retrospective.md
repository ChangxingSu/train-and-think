# /retrospective — Document Experiment Learnings

Analyze a completed training run and create a structured retrospective document.

## Usage
`/retrospective [run_dir]`

## Instructions

1. **Load knowledge context** — Read:
   - `docs/knowledge/tensorboard.md`
   - `docs/knowledge/lightning.md`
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

   Also read Hydra config if available (`.hydra/config.yaml`, `.hydra/overrides.yaml`).

3. **Review conversation history** — Look back through the current chat session for:
   - Any `/check` outputs for this run (health checks, warnings, recommendations)
   - Debugging discussions, config changes, or observations the user made
   - Decisions made during the experiment (why they changed LR, stopped early, etc.)

   This conversation context is valuable — it captures the *reasoning* behind decisions
   that metrics alone cannot show. Incorporate relevant discussion points into the
   retrospective.

4. **Ask the user** these questions (use AskUserQuestion or just ask in chat):
   - What was the **hypothesis** for this experiment?
   - What was the **outcome**? (success / partial success / failure)
   - Any **surprises** or unexpected observations?
   - What **name** should this retrospective have? (used in filename)

5. **Generate the retrospective** markdown with this structure:

   ```markdown
   # Retrospective: <name>
   **Date**: YYYY-MM-DD
   **Run directory**: <path>
   **Metrics snapshot**: <path to TSV>
   **Outcome**: success / partial / failure

   ## Hypothesis
   <user's hypothesis>

   ## Config Summary
   - Model: ...
   - Key hyperparameters: ...
   - Training duration: ...

   ## Results
   ### Final Metrics
   | Metric | Value |
   |--------|-------|
   | train/loss | ... |
   | val/loss | ... |

   ### Training Dynamics
   - Convergence behavior (how fast, any plateaus)
   - Overfitting analysis
   - Notable events (spikes, NaN, etc.)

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
   - [ ] ...
   - [ ] ...
   ```

6. **Save the file** to `docs/retrospectives/YYYY-MM-DD_<name>.md`
   - Use today's date
   - Slugify the name (lowercase, hyphens, no spaces)

7. **Confirm** with the user and show a brief summary of what was documented.
