# RL Optimal Dispatch

Research code for training and evaluating reinforcement-learning agents on a
long-term hydrothermal dispatch problem. The project compares tabular
Q-learning with PPO and A2C in stochastic Markov, historical, and deterministic
inflow settings.

The command-line entry point is `main.py`; detailed setup, data, output, and
experiment instructions are in [docs/README.md](docs/README.md).

## Quick start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m main --alg ql --mode train_eval --det 0 --total-episodes 3000 --mode-eval historico
```

For GPU setup and verification, see [docs/CONFIGURACION_GPU.md](docs/CONFIGURACION_GPU.md).
