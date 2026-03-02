# Train-and-Think — Project Plan

## Vision

A Claude Code skill that acts as an experiment partner for deep learning researchers. It reads real data from training runs (TensorBoard events, Hydra configs, checkpoints) and provides structured analysis, documentation, and advice.

## Architecture

### Layer 1: Data Extraction (`scripts/`)

Python scripts that Claude calls via Bash to pull structured data from experiment artifacts.

| Script | Input | Output |
|--------|-------|--------|
| `tb_extract.py` | TensorBoard event dir | JSON of scalar metrics (loss, lr, accuracy, etc.) |

These scripts are **tools for Claude**, not for the user directly. They convert binary/complex formats into text Claude can reason over.

### Layer 2: Knowledge Base (`docs/knowledge/`)

Markdown files that get loaded as context when skills run. Contains:

- **hydra.md** — How Hydra configs work, override syntax, multirun patterns
- **lightning.md** — Lightning Trainer flags, callback patterns, common pitfalls
- **tensorboard.md** — Log structure, metric naming conventions, how to interpret scalars
- **common_issues.md** — Catalog of training failure modes and fixes (gradient explosion, mode collapse, lr too high/low, overfitting patterns, etc.)

### Layer 3: Skills (`.claude/skills/`)

Three user-facing slash commands:

#### `/check` — Experiment Health Check
1. Find TensorBoard event files in the specified or auto-detected run directory
2. Run `tb_extract.py` to get metrics as JSON
3. Read Hydra config (`.hydra/config.yaml`, `overrides.yaml`)
4. Analyze:
   - Is loss decreasing? At what rate?
   - Any NaN/Inf values?
   - Learning rate schedule looks correct?
   - GPU utilization (if logged)?
   - Overfitting signals (train vs val gap)?
5. Report findings with severity levels (OK / WARNING / ERROR)

#### `/retrospective` — Document Learnings
1. Run full `/check` analysis
2. Ask user for:
   - What was the hypothesis?
   - What was the outcome? (success / partial / failure)
   - Any surprises?
3. Generate a structured retrospective markdown file:
   - Config summary
   - Metric summary (final values, convergence behavior)
   - Hypothesis vs outcome
   - Key learnings
   - Suggested follow-ups
4. Save to `docs/retrospectives/YYYY-MM-DD_<name>.md`

#### `/advise` — Synthesize & Recommend
1. Read all files in `docs/retrospectives/`
2. Identify patterns across experiments:
   - What worked? What didn't?
   - Which hyperparams were most impactful?
   - What hasn't been tried yet?
3. Reference knowledge base for best practices
4. Output a prioritized list of next experiments with rationale

## Implementation Phases

### Phase 1: Foundation (Current)
- [x] Project init (CLAUDE.md, docs/plan.md, git)
- [ ] `tb_extract.py` — TensorBoard event file parser
- [ ] Knowledge base — initial docs for Hydra, Lightning, TensorBoard, common issues

### Phase 2: Core Skills
- [ ] `/check` skill definition
- [ ] `/retrospective` skill definition
- [ ] `/advise` skill definition

### Phase 3: Refinement
- [ ] Test with real experiment data
- [ ] Expand common_issues.md based on real debugging sessions
- [ ] Add support for custom metrics and domain-specific checks (e.g., protein design metrics)

## Design Decisions

- **Scripts output JSON** — structured data is easier for Claude to reason over than raw text
- **Knowledge as markdown** — keeps context readable and editable by humans too
- **Retrospectives as files** — creates a persistent, searchable experiment journal
- **No database** — filesystem is the source of truth, stays simple and portable
