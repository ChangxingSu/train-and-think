# /advise — Synthesize Experiment Advice

Read all retrospectives and synthesize patterns into actionable next-experiment recommendations.

## Usage
`/advise`

## Instructions

1. **Load knowledge context** — Read:
   - `docs/knowledge/common_issues.md`
   - `docs/knowledge/lightning.md`
   - `docs/knowledge/hydra.md`

2. **Read all retrospectives** — Glob for `docs/retrospectives/*.md` and read each one.

   If no retrospectives exist, tell the user to run `/retrospective` first.

3. **Analyze across experiments** — Identify:
   - **What has been tried**: List all experiments with their key config differences
   - **What worked**: Which configs/approaches led to success or improvement
   - **What failed**: Which approaches didn't work, and why
   - **Hyperparameter trends**: Which params had the most impact (e.g., LR, batch size, model size)
   - **Gaps**: What hasn't been tried yet that could be promising

4. **Generate advice** with this structure:

   ```markdown
   ## Experiment Advice — YYYY-MM-DD

   ### Experiment History Summary
   | # | Date | Name | Outcome | Key Change |
   |---|------|------|---------|------------|
   | 1 | ... | ... | ✅/⚠️/❌ | ... |

   ### Patterns Observed
   - ...

   ### What's Working
   - ...

   ### What's Not Working
   - ...

   ### Recommended Next Experiments

   #### Priority 1: <name>
   **Rationale**: ...
   **Config changes**:
   ```yaml
   model.lr: 0.001
   model.hidden_size: 512
   ```
   **Expected outcome**: ...

   #### Priority 2: <name>
   ...

   ### Things to Avoid
   - ...
   ```

5. **Output directly** to the user (don't save as a file unless asked).

6. **Be specific** — Reference actual values from retrospectives. Don't give generic advice like "try different learning rates" — instead say "LR=0.001 worked best in experiment #3, try 0.0005 and 0.002 around that".
