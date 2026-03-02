# /retrospective — Document Experiment Learnings

Analyze a completed training run and create a structured retrospective document.

## Usage
`/retrospective [run_dir]`

## Instructions

1. **Load knowledge context** — Read:
   - `docs/knowledge/tensorboard.md`
   - `docs/knowledge/lightning.md`
   - `docs/knowledge/common_issues.md`

2. **Run a full check first** — Execute the same analysis as `/check` to gather metrics and config data:
   ```bash
   python scripts/tb_extract.py <logdir>
   ```
   Also read Hydra config if available.

3. **Ask the user** these questions (use AskUserQuestion or just ask in chat):
   - What was the **hypothesis** for this experiment?
   - What was the **outcome**? (success / partial success / failure)
   - Any **surprises** or unexpected observations?
   - What **name** should this retrospective have? (used in filename)

4. **Generate the retrospective** markdown with this structure:

   ```markdown
   # Retrospective: <name>
   **Date**: YYYY-MM-DD
   **Run directory**: <path>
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

   ## Key Learnings
   1. ...
   2. ...

   ## Suggested Follow-ups
   - [ ] ...
   - [ ] ...
   ```

5. **Save the file** to `docs/retrospectives/YYYY-MM-DD_<name>.md`
   - Use today's date
   - Slugify the name (lowercase, hyphens, no spaces)

6. **Confirm** with the user and show a brief summary of what was documented.
