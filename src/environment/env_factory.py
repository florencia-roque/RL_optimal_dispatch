# src/environment/env_factory.py

from __future__ import annotations
from gymnasium.wrappers import TimeLimit
from src.environment.hydrothermal_env_continuous import HydroThermalEnvCont
from src.environment.hydrothermal_env_tabular import HydroThermalEnvTab
from src.environment.wrappers import OneHotFlattenObs, TimeFeatureWrapper

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _normalize_alg(alg: str) -> str:
    a = alg.strip().lower()
    if a in {"qlearning", "q_learning", "q-learning", "ql"}:
        return "ql"
    if a in {"ppo"}:
        return "ppo"
    if a in {"a2c"}:
        return "a2c"
    return a

def make_base_env(alg: str, modo: str, seed=None, is_eval: bool = False):
    """Create the Gymnasium environment and apply algorithm-specific wrappers.

    Args:
        alg: Algorithm name or Q-learning alias.
        modo: Inflow mode, either ``"markov"`` or ``"historico"``.
        seed: Optional random seed for the environment.
        is_eval: Select sequential rather than random scenario sampling.

    Returns:
        The base environment wrapped with a time limit and, for PPO/A2C,
        flattened observations and a remaining-time feature.
    """
    alg_n = _normalize_alg(alg)

    if alg_n in {"ppo", "a2c"}:
        env = HydroThermalEnvCont(modo=modo, seed=seed, is_eval=is_eval)
        env = OneHotFlattenObs(env)
    elif alg_n == "ql":
        env = HydroThermalEnvTab(seed=seed, is_eval=is_eval)
    else:
        raise ValueError(f"Algoritmo desconocido en env_factory: {alg}")

    inner = env.unwrapped
    T_MAX = getattr(inner, "T_MAX", None)
    if T_MAX is None:
        raise AttributeError("El entorno no tiene atributo T_MAX definido.")
    
    max_steps = int(T_MAX) + 1
    env = TimeLimit(env, max_episode_steps=int(T_MAX) + 1)

    # Inyectamos el tiempo restante solo a los algoritmos de aproximación continua
    if alg_n in {"ppo", "a2c"}:
        env = TimeFeatureWrapper(env, max_steps=max_steps)

    return env

# -----------------------------------------------------------------------------
# Entrenamiento / Evaluación
# -----------------------------------------------------------------------------

def make_train_env(alg: str, deterministico: int = 0, seed: int = None):
    """Build a training environment, using Markov inflows when stochastic.

    Args:
        alg: Algorithm name or Q-learning alias.
        deterministico: ``1`` for deterministic inflows, otherwise stochastic.
        seed: Optional random seed.

    Returns:
        A wrapped Gymnasium environment configured for training.
    """
    env = make_base_env(alg, "markov", seed=seed, is_eval=False)
    inner = env.unwrapped

    if hasattr(inner, "DETERMINISTICO"):
        inner.DETERMINISTICO = deterministico  

    if hasattr(inner, "MODO") and deterministico == 0:
        inner.MODO = "markov"

    return env

def make_eval_env(alg: str, modo: str, deterministico: int = 0, seed: int = None):
    """Build an evaluation environment for the requested inflow source.

    Args:
        alg: Algorithm name or Q-learning alias.
        modo: Stochastic inflow mode, ``"markov"`` or ``"historico"``.
        deterministico: ``1`` to use the deterministic inflow series.
        seed: Optional random seed.

    Returns:
        Wrapped Gymnasium environment. When deterministic inflows are selected,
        ``modo`` does not affect the inflow source.
    """
    env = make_base_env(alg, modo, seed=seed, is_eval=True)
    inner = env.unwrapped

    # deterministico = int(getattr(inner, "DETERMINISTICO", 0))

    if hasattr(inner, "DETERMINISTICO"):
        inner.DETERMINISTICO = deterministico  
    
    # Caso determinístico: no hay aleatoriedad; no corresponde elegir modo.
    if deterministico == 1:
        return env
    
    # Caso estocástico: se aplica el modo solicitado (markov o historico).
    if hasattr(inner, "MODO"):
        inner.MODO = str(modo).lower()

    return env