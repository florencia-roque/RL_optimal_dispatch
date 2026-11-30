# RL Optimal Dispatch

This repository trains and evaluates reinforcement-learning policies for
long-term hydrothermal dispatch. It models the Claire reservoir, renewable and
thermal generation, demand, and inflow uncertainty. The supported agents are
tabular Q-learning, PPO (recurrent PPO from `sb3-contrib`), and A2C
(Stable-Baselines3).

## Requirements and installation

Use Python 3.10 or 3.11 with pip. Run commands from the repository root.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Linux or macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The dependency list is maintained in `requirements.txt`. GPU acceleration is
optional; PPO and A2C select CUDA when the installed PyTorch build reports it
available, and otherwise use the CPU. See
[GPU configuration](CONFIGURACION_GPU.md).

## Entry point and options

`main.py` is the supported entry point for training, evaluation, and tuning:

```text
python -m main --alg {ppo,a2c,ql} --mode {train,train_eval,eval,eval_multiple_seeds,eval_multiple_seeds_posteval,tune}
```

Useful options:

| Option | Default | Description |
| --- | --- | --- |
| `--det` | `0` | `0` uses stochastic inflows; `1` uses deterministic inflows. |
| `--total-episodes` | algorithm-dependent | Training episodes; Q-learning defaults to 3000 and PPO/A2C to 2000. |
| `--mode-eval` | `historico` | Stochastic evaluation data: `markov` or `historico`. |
| `--n-eval-episodes` | `114` | Number of evaluation episodes. |
| `--window-weeks` | `156` | Episode window for PPO/A2C evaluation. |
| `--stride-weeks` | `52` | Start-week spacing for PPO/A2C evaluation windows. |
| `--num-pasos` | `156` | Maximum evaluation steps for Q-learning. |
| `--n-envs` | `8` | Parallel environments for A2C and evaluation. |
| `--a2c-dummy` | off | Legacy A2C option; training currently uses `DummyVecEnv` either way. |
| `--n-trials` | `50` | Number of Optuna trials when `--mode tune` is selected. |

With `--det 1`, the deterministic inflow series is used; `--mode-eval` does not
select a stochastic inflow source.

## Examples

Train Q-learning:

```bash
python -m main --alg ql --mode train --det 0 --total-episodes 3000
```

Train PPO and evaluate the latest saved model on historical inflows:

```bash
python -m main --alg ppo --mode train_eval --det 0 --total-episodes 2000 --mode-eval historico
```

Evaluate the latest A2C model:

```bash
python -m main --alg a2c --mode eval --det 0 --mode-eval markov --n-eval-episodes 114
```

Run evaluation across the fixed seed set configured in `main.py`:

```bash
python -m main --alg ql --mode eval_multiple_seeds --mode-eval historico
```

`eval_multiple_seeds_posteval` aggregates scenario and summary CSV files from
previous multi-seed Markov evaluations. `tune` runs the Optuna study and writes
trial results under `results/tuning/`.

## Data

The environments read source workbooks and processed Claire inflow data from
these locations:

- `data/raw/mop/`: renewable generation, demand, and deterministic inflow
  workbooks.
- `data/raw/markov/`: historical Claire inflow workbook.
- `data/processed/`: `aporte_claire.csv`, `hidrologia_claire.csv`, and
  `matrices_markov_claire.csv`.

To regenerate the processed Claire datasets from
`data/raw/claire/datosProcHistorico.xlt`, run:

```bash
python -m src.preprocessing.claire_inflows
```

The preprocessing script sums reservoir inflows, classifies weekly hydrology
into five classes, and writes the inflow, classification, and transition-matrix
CSVs under `data/processed/`.

## Code layout

- `main.py`: command-line argument parsing and experiment orchestration.
- `src/environment/`: Gymnasium continuous and tabular environments, wrappers,
  environment factory, and tabular state encoding.
- `src/rl_algorithms/`: PPO, A2C, and Q-learning agents.
- `src/evaluation/`: SB3 sliding-window evaluation and evaluation output
  generation.
- `src/preprocessing/`: Claire inflow data preparation.
- `src/utils/`: configuration, file paths and I/O, metrics, callbacks,
  multi-seed aggregation, and hyperparameter tuning.
- `tools/`: plotting and statistical-analysis utilities.
- `extra/`: older interactive and metric scripts retained for reference.

## Generated outputs

Runtime outputs are written under the ignored `results/` directory:

- `results/models/<algorithm>/`: trained model files and PPO normalization
  statistics.
- `results/evaluations/<algorithm>/`: evaluation summaries and per-scenario
  CSV files.
- `results/figures/<algorithm>/`: training plots and reward CSV data.
- `results/logs/ppo_training/`: PPO training logs.
- `results/tuning/`: Optuna trial CSV files.
- `results/videos/`: videos created by the recording scripts.

The directories are created as needed. `results/` is excluded from version
control, as are virtual environments and Python bytecode.

## License and authors

This project is intended for academic and research purposes.

- Florencia Roque
- Matías Rama
- Ignacio Salas
- Mónica Carle
- Magdalena Irurtia
- Rodrigo Porteiro
