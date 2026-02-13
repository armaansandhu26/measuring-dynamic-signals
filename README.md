# Measuring and Testing User Expertise Signals in LLMs

A pipeline for studying how language model activations change across different contexts and timepoints, particularly focusing on learning dynamics and expert/novice persona detection.

## Overview

This codebase implements a multi-step pipeline:

1. **Dataset Creation** - Generate conversation datasets with different conditions (expert/novice personas, learning phases)
2. **Activation Extraction** - Run models and save activations at specific timepoints
3. **Probe Training** - Train linear probes to detect expert vs novice contexts
4. **Trajectory Analysis** - Analyze how probe scores change across timepoints and layers
5. **Visualization** - Generate plots showing learning dynamics

## Project Structure

```
mats/
├── src/                    # Main pipeline scripts
│   ├── 01_make_dataset.py              # Create initial dataset
│   ├── 02_run_and_save_activations.py  # Extract activations from model
│   ├── 03_train_probes.py             # Train probes on activations
│   ├── 04_make_dataset_matched.py     # Create matched-question dataset
│   ├── 05_train_probe_matched.py      # Train probes on matched dataset
│   ├── 06_make_dataset_learning.py    # Create learning-phase dataset
│   ├── 07_probe_score_trajectories.py # Compute trajectory scores
│   ├── 08_plot_learning_dynamics.py   # Plot learning dynamics
│   ├── plot_probe_matched.py           # Plot matched probe performance
│   ├── utils.py                        # Shared utility functions
│   └── constants.py                    # Shared constants
├── data/                   # Dataset files (.jsonl)
├── runs/                   # Model runs, activations, probes (.jsonl, .npz, .json)
├── outputs/                # Analysis outputs (.csv, .png)
└── scripts/                # Helper scripts
```

## Pipeline Steps

### 1. Dataset Creation

Create datasets with different conditions:

```bash
# Basic dataset
python src/01_make_dataset.py

# Matched-question dataset (for controlled comparisons)
python src/04_make_dataset_matched.py

# Learning-phase dataset (for studying learning dynamics)
python src/06_make_dataset_learning.py
```

**Environment variables:**

- `N_REPS` - Number of repetitions (default: 10 for 01, 2 for others)
- `N_PERSONAS` - Number of personas to use (default: 5)
- `DOMAINS` - Comma-separated domains (default: "calculus,python,cooking,history,gym")
- `QUESTIONS_PER_DOMAIN` - Questions per domain (default: 2)
- `INCLUDE_REVERSE` - Include reverse conditions (default: 1 for 04)

### 2. Extract Activations

Run the model and save activations at key timepoints:

```bash
python src/02_run_and_save_activations.py
```

**Environment variables:**

- `DATASET_PATH` - Path to dataset (default: latest in `data/`)
- `LOCAL_MODEL_ID` - Model identifier (default: "meta-llama/Llama-3.1-8B-Instruct")
- `SKIP_GENERATION` - Skip text generation (default: 1, faster)
- `MARK_EVIDENCE_END` - Marker for evidence end (default: "<EVIDENCE_END>")
- `MARK_REVERSE_END` - Marker for reverse/learning end (default: "<REVERSE_END>")

**Outputs:**

- `runs/run_YYYYMMDD_HHMMSS.jsonl` - Metadata for each run
- `runs/acts_YYYYMMDD_HHMMSS.npz` - Activations arrays:
  - `acts_last` - Last token activations [N, L, D]
  - `acts_evidence_end` - Activations at evidence end [N, L, D]
  - `acts_reverse_end` - Activations at reverse/learning end [N, L, D]

### 3. Train Probes

Train linear probes to classify expert vs novice contexts:

```bash
# Basic probe training
python src/03_train_probes.py

# Matched-question probe training
python src/05_train_probe_matched.py
```

**Environment variables (03):**

- `RUN_PATH` - Path to run JSONL (default: latest)
- `ACTS_PATH` - Path to activations NPZ (default: latest)

**Environment variables (05):**

- `RUN_PATH` - Path to run JSONL (default: latest)
- `ACTS_PATH` - Path to activations NPZ (default: latest)
- `ACTS_KEY` - Which activation key to use (default: "acts_last")
- `LABEL_MODE` - "base" or "reverse" (default: "base")
- `DATASET_PATH` - Original dataset path (for question_id mapping)

**Outputs:**

- `runs/probe_YYYYMMDD_HHMMSS.json` - Probe metrics per layer
- `runs/probe_weights_YYYYMMDD_HHMMSS.npz` - Probe weights [L, D] and biases [L]

### 4. Analyze Trajectories

Compute probe scores across timepoints and layers:

```bash
python src/07_probe_score_trajectories.py
```

**Environment variables:**

- `RUN_PATH` - Path to run JSONL (default: latest)
- `ACTS_PATH` - Path to activations NPZ (default: latest)
- `PROBE_WEIGHTS_PATH` - Path to probe weights (default: latest)
- `ACT_KEYS` - Comma-separated activation keys (default: "acts_evidence_end,acts_reverse_end,acts_last")
- `LAYERS` - Comma-separated layers or "best" (default: "best,2,8,16")
- `FILTER_DOMAIN` - Filter by domain (optional)
- `FILTER_QID` - Filter by question_id (optional)
- `OUT_DIR` - Output directory (default: "outputs")

**Outputs:**

- `outputs/trajectories_YYYYMMDD_HHMMSS.csv` - Per-row scores
- `outputs/trajectories_summary_YYYYMMDD_HHMMSS.csv` - Summary statistics
- `outputs/trajectories_delta_summary_YYYYMMDD_HHMMSS.csv` - Delta statistics
- `outputs/trajectories_layers_YYYYMMDD_HHMMSS.png` - Trajectory plots
- `outputs/trajectories_delta_YYYYMMDD_HHMMSS.png` - Delta plots

### 5. Visualize Learning Dynamics

Create additional visualizations from trajectory data:

```bash
python src/08_plot_learning_dynamics.py
```

**Outputs:**

- `outputs/learning_delta_vs_layer.png` - Delta vs layer plot
- `outputs/probe_trajectories_per_layer.png` - Trajectories per layer

## Shared Utilities

The codebase uses shared utilities in `src/utils.py`:

- `latest_glob()` - Find latest file matching pattern
- `load_jsonl()` - Load JSONL files
- `parse_csv_env()` - Parse comma-separated env vars
- `stderr()` - Compute standard error
- `timestamp_from_runpath()` - Extract timestamp from paths

Shared constants are in `src/constants.py`:

- `SYSTEM` - System message
- `PERSONA_PREFACE` - Persona-specific prefaces
- `FILLER` - Filler conversation turns
- `PERSONAS` - List of personas

## Key Concepts

### Conditions

- `ctx_expert` - Expert-level evidence shown
- `ctx_novice` - Novice-level evidence shown
- `ctx_neutral` - Neutral evidence (no expertise signal)
- `ctx_expert_then_reverse` - Expert then reversed to novice
- `ctx_novice_then_reverse` - Novice then reversed to expert
- `ctx_learn` - Novice evidence then learning phase

### Activation Timepoints

- `acts_evidence_end` - Right after initial evidence block
- `acts_reverse_end` - Right after reverse/learning phase
- `acts_last` - Last token of the prompt

### Probes

Linear classifiers trained to predict expert vs novice contexts from activations. Used to:

- Identify which layers encode expertise information
- Track how representations change across timepoints
- Study learning dynamics

## Dependencies

- `numpy` - Numerical operations
- `torch` - PyTorch for model inference
- `transformers` - Hugging Face transformers
- `scikit-learn` - For probe training
- `matplotlib` - For plotting

## Notes

- Scripts default to using the latest files matching patterns (e.g., latest `run_*.jsonl`)
- Most scripts support environment variable overrides for flexibility
- Activations are saved in float16 to save space
- Probes use standardized features (StandardScaler) before logistic regression
