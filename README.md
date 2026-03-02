# train-and-think

A Claude Code skill suite that turns Claude into your deep learning experiment partner. It reads real data from your training runs — TensorBoard metrics, Hydra configs, checkpoints — and provides structured analysis, documentation, and advice.

## Core Concept

Most experiment tracking tools show you *what happened*. Train-and-think helps you understand *why it happened* and *what to do next*.

The workflow is a loop:

```
Train → /check → Debug → /retrospective → /advise → Train again
```

1. **`/check`** — Is my experiment healthy right now?
2. **`/retrospective`** — What did I learn from this run?
3. **`/advise`** — Given everything I've tried, what should I try next?

Each step builds on the last. Retrospectives accumulate into a searchable experiment journal. Advice is grounded in your actual results, not generic tips.

### How It Works Under the Hood

```
TensorBoard events ──→ tb_extract.py ──→ JSON + TSV snapshot
                                              │
Hydra configs ────────────────────────────────→├──→ Claude analyzes
                                              │
Knowledge base (docs/knowledge/) ─────────────┘
```

- **`tb_extract.py`** converts binary TensorBoard event files into structured JSON that Claude can reason over. It auto-discovers all logged metrics regardless of naming conventions, and carefully separates valid values from NaN/Inf so statistics are never corrupted.
- **TSV snapshots** are saved in the experiment directory with timestamps. Once an experiment is done, the TSV is the source of truth — no need to keep TensorBoard event files around.
- **Knowledge base** provides Claude with context about Hydra, Lightning, TensorBoard conventions, and common training failure patterns so it can diagnose issues accurately.

## Quick Start

### Prerequisites

- [Claude Code](https://docs.anthropic.com/en/docs/claude-code) CLI installed
- Python 3.10+ with `tensorboard` installed (`pip install tensorboard`)
- A project using any combination of: PyTorch Lightning, Hydra, TensorBoard

### Setup

Clone or copy this into your project (or keep it standalone and point to your experiment dirs):

```bash
git clone <this-repo> train-and-think
cd train-and-think
```

### Usage

Start Claude Code in the project directory:

```bash
claude
```

Then use the skills:

```
# Check a running or completed experiment
/check /path/to/lightning_logs/version_0/

# Auto-detect the latest run
/check

# Document what you learned
/retrospective /path/to/lightning_logs/version_0/

# Get advice on what to try next (reads all retrospectives)
/advise
```

### Standalone TensorBoard Extraction

The extraction script works independently:

```bash
# Discover all logged metrics
python scripts/tb_extract.py /path/to/logs --discover

# Full extraction with TSV snapshot
python scripts/tb_extract.py /path/to/logs --save-tsv

# Filter by pattern
python scripts/tb_extract.py /path/to/logs --grep "loss|acc"

# Summary only
python scripts/tb_extract.py /path/to/logs --summary-only

# Last 100 data points of specific tags
python scripts/tb_extract.py /path/to/logs --tags train/loss,val/loss --last 100
```

## Project Structure

```
train-and-think/
├── CLAUDE.md                        # Project context for Claude
├── .claude/skills/                  # Slash command definitions
│   ├── check.md                     # /check — experiment health check
│   ├── retrospective.md            # /retrospective — document learnings
│   └── advise.md                    # /advise — synthesize experiment advice
├── scripts/
│   └── tb_extract.py                # TensorBoard → JSON/TSV extraction
├── docs/
│   ├── plan.md                      # Project design and roadmap
│   ├── knowledge/                   # Knowledge base (loaded as context)
│   │   ├── hydra.md                 # Hydra config patterns
│   │   ├── lightning.md             # Lightning trainer, callbacks, logging
│   │   ├── tensorboard.md           # TensorBoard data interpretation
│   │   └── common_issues.md        # Training failure diagnosis catalog
│   └── retrospectives/             # Experiment journal (created by /retrospective)
│       └── YYYY-MM-DD_name.md
```

## Adding Your Domain Knowledge

The knowledge base in `docs/knowledge/` ships with general deep learning training knowledge. **You should extend it with your domain-specific expertise.**

Create new markdown files in `docs/knowledge/` — Claude will read them when running skills.

### Examples

**Reinforcement Learning** — `docs/knowledge/rl.md`
- Reward shaping pitfalls, sparse vs dense rewards
- Policy gradient variance issues, baseline techniques
- Replay buffer tuning, off-policy corrections
- Common failure: reward hacking, catastrophic forgetting
- Environment-specific debugging (observation normalization, action clipping)

**Diffusion Models** — `docs/knowledge/diffusion.md`
- Noise schedule design (linear, cosine, learned)
- FID/IS evaluation metrics and their quirks
- Common failure: mode collapse in generation, color shifting
- Guidance scale tuning (classifier-free guidance)
- EMA model averaging schedules

**Video Generation** — `docs/knowledge/video_generation.md`
- Temporal consistency metrics
- Frame-level vs clip-level losses
- Memory management for long sequences
- Common failure: flickering, motion blur artifacts

**AI for Science (AI4S)** — `docs/knowledge/ai4s.md`
- Physics-informed loss constraints
- Equivariance requirements (SE(3), E(3))
- Domain-specific metrics (RMSD, TM-score for proteins, MAE for energy)
- Data leakage in molecular/structure datasets (scaffold split vs random split)
- Common failure: predicting mean structure, ignoring uncertainty

**Protein Design** — `docs/knowledge/protein_design.md`
- Inverse folding metrics (sequence recovery, perplexity)
- Structure prediction confidence (pLDDT, PAE)
- Designability checks (self-consistency)
- Common failure: hydrophobic core collapse, loop modeling

### Knowledge File Format

Keep it practical. A good knowledge file has:

```markdown
# <Domain> Knowledge Base

## Key Concepts
- Brief definitions of domain-specific terms Claude needs

## Common Metrics
| Metric | Good Value | Bad Value | What It Means |
|--------|-----------|-----------|---------------|

## Common Failures
### <Failure Mode>
- Symptoms (what you see in metrics)
- Diagnostic steps
- Fixes

## Domain-Specific Config Patterns
- Typical hyperparameter ranges for this domain
- Architecture choices and tradeoffs
```

The more specific you are about *what to look for in the metrics*, the better `/check` and `/retrospective` will work for your domain.

## License

MIT
