# src/evaluation/eval_config.py

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable

from src.utils.paths import timestamp, mode_tag

# =========================
# Config común (header)
# =========================

@dataclass(frozen=True)
class EvalHeader:
    """Names and inflow settings shared by saved evaluation outputs."""

    fecha: str
    mode_tag_str: str
    deterministico: int
    mode_eval: str

def build_eval_header_from_env(*, env, mode_eval: str, multiple_seeds: bool) -> EvalHeader:
    """Build an output header using the settings of an initialized environment.

    Args:
        env: Gymnasium environment, possibly wrapped.
        mode_eval: Inflow mode used for evaluation.
        multiple_seeds: Whether output names should identify a multi-seed run.

    Returns:
        Evaluation timestamp, mode tag, and normalized inflow settings.
    """
    inner = env.unwrapped
    deterministico = int(getattr(inner, "DETERMINISTICO", 0))
    modo = str(mode_eval).lower()

    fecha = timestamp()
    mode_tag_str = mode_tag(deterministico, modo, multiple_seeds=multiple_seeds)

    return EvalHeader(
        fecha=fecha,
        mode_tag_str=mode_tag_str,
        deterministico=deterministico,
        mode_eval=modo,
    )

# =========================
# Config para SB3 paralelo
# =========================

@dataclass(frozen=True)
class EvalContext:
    """Metadata and environment factories for a vectorized SB3 evaluation."""

    fecha: str
    mode_tag_str: str
    deterministico: int
    mode_eval: str
    env_fns: list[Callable[[], object]]  # callables que construyen envs

def build_sb3_eval_context(
    *,
    alg: str,
    n_envs: int,
    mode_eval: str = "historico",
    deterministico: int = 0,
    seed = None,
    multiple_seeds: bool = False
) -> EvalContext:
    """Create reproducibly seeded environment factories for PPO/A2C evaluation.

    Args:
        alg: ``"ppo"`` or ``"a2c"``.
        n_envs: Number of environments to construct.
        mode_eval: Stochastic inflow mode, either ``"markov"`` or ``"historico"``.
        deterministico: ``1`` selects deterministic inflows.
        seed: Optional base seed; each environment receives a consecutive seed.
        multiple_seeds: Whether the output mode tag represents seed aggregation.

    Returns:
        Context containing the environment factories and output metadata.
    """
    from src.environment.env_factory import make_eval_env

    modo = str(mode_eval).lower()

    env_fns = [lambda m=modo: make_eval_env(alg, modo=m, deterministico=deterministico, seed=seed + i if seed is not None else None) for i in range(n_envs)]

    tmp_env = env_fns[0]()
    inner = tmp_env.unwrapped
    deterministico = int(getattr(inner, "DETERMINISTICO", 0))
    tmp_env.close()

    fecha = timestamp()
    mode_tag_str = mode_tag(deterministico, modo, multiple_seeds=multiple_seeds)

    return EvalContext(
        fecha=fecha,
        mode_tag_str=mode_tag_str,
        deterministico=deterministico,
        mode_eval=modo,
        env_fns=env_fns,
    )