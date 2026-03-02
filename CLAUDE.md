# Train-and-Think

A Claude Code skill suite for deep learning experiment management — debugging training runs, designing experiments, and learning from results.

## Tech Stack

- **Hydra** — config management for experiments
- **PyTorch Lightning** — training framework
- **TensorBoard** — metric logging and visualization

## Project Structure

```
.claude/skills/          # Claude Code skill definitions
  check.md               # /check — inspect experiment status
  retrospective.md       # /retrospective — document learnings
  advise.md              # /advise — synthesize advice from retrospectives
scripts/                 # Utility scripts for data extraction
  tb_extract.py          # Extract metrics from TensorBoard event files
docs/
  plan.md                # Project plan and design
  knowledge/             # Knowledge base for DL training patterns
    hydra.md             # Hydra conventions and patterns
    lightning.md         # Lightning best practices
    tensorboard.md       # TensorBoard data extraction reference
    common_issues.md     # Common training issues and solutions
```

## Conventions

- Experiment configs live in Hydra config dirs (typically `configs/`)
- TensorBoard logs are in `lightning_logs/` or `outputs/` (Hydra default)
- Retrospectives are stored as markdown in `docs/retrospectives/`
- All scripts use Python 3.10+

## Skill Usage

- `/check [run_dir]` — Parse TensorBoard logs + Hydra configs, report experiment health
- `/retrospective [run_dir]` — Analyze a completed run, document findings in `docs/retrospectives/`
- `/advise` — Read all retrospectives, synthesize patterns and next-experiment recommendations
