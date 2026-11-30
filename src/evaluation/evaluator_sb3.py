# src/evaluation/evaluator_sb3.py

from __future__ import annotations
import numpy as np
import pandas as pd

def _try_normalize_obs(vec_env, obs):
    """
    Intenta normalizar una observación manual si el entorno es VecNormalize.
    Maneja el caso de wrappers anidados buscando el método 'normalize_obs'.
    """
    # Si el entorno tiene el método normalize_obs (es VecNormalize o hereda de él)
    if hasattr(vec_env, "normalize_obs"):
        try:
            return vec_env.normalize_obs(obs)
        except Exception:
            # En caso de incompatibilidad de formas (ej. batch vs single), retornamos original
            # pero generalmente VecNormalize maneja broadcasting de numpy correctamente.
            return obs
    return obs

def evaluar_sb3_parallel_sliding(
    model,
    n_eval_episodes: int,
    window_weeks: int = 156,
    stride_weeks: int = 52,
    deterministic: bool = True,
    vec_env = None,
):
    """Evaluate an SB3 model over fixed-length, overlapping environment windows.

    Each episode starts ``stride_weeks`` after the previous one and is limited
    to ``window_weeks`` steps. Environments are reused as episodes complete.

    Args:
        model: Stable-Baselines3 model with a ``predict`` method.
        n_eval_episodes: Number of evaluation windows to run.
        window_weeks: Maximum number of steps in each window.
        stride_weeks: Spacing, in weeks, between consecutive window starts.
        deterministic: Whether model prediction uses deterministic actions.
        vec_env: Initialized SB3 vector environment.

    Returns:
        A tuple of per-time-step average results and all collected step records.
    """
    n_envs = vec_env.num_envs

    next_episode_id = 0
    active_episode_id = -np.ones(n_envs, dtype=int)

    state = None
    episode_start = np.ones((n_envs,), dtype=bool)

    resultados = []
    finished = 0
    steps_left = np.full(n_envs, window_weeks, dtype=int)

    # -----------------------
    # Reset inicial por env
    # -----------------------
    obs_list = [None] * n_envs

    for i in range(n_envs):
        if next_episode_id < n_eval_episodes:
            start_week = next_episode_id * stride_weeks
            # Obtenemos obs CRUDA
            obs_i, _info = vec_env.env_method("reset", indices=i, options={"start_week": start_week})[0]
            
            # CORRECCION CRITICA: normalizar manualmente
            obs_i = _try_normalize_obs(vec_env, obs_i)
            
            active_episode_id[i] = next_episode_id
            next_episode_id += 1
            steps_left[i] = window_weeks
        else:
            obs_i, _info = vec_env.env_method("reset", indices=i)[0]
            # También normalizar aquí por consistencia
            obs_i = _try_normalize_obs(vec_env, obs_i)
            
            active_episode_id[i] = -1
            steps_left[i] = window_weeks

        obs_list[i] = obs_i

    obs = _stack_obs(obs_list)

    # =======================
    # Loop de evaluación
    # =======================
    while finished < n_eval_episodes:
        # Predict (recurrente o no)
        try:
            action, state = model.predict(
                obs, state=state, episode_start=episode_start, deterministic=deterministic
            )
        except TypeError:
            action, _ = model.predict(obs, deterministic=deterministic)

        obs2, rewards, dones, infos = vec_env.step(action)
        # NOTA: obs2 ya viene normalizado porque sale de step(), no necesitamos tocarlo.

        rewards_np = np.asarray(rewards).reshape(-1)
        dones_np = np.asarray(dones).reshape(-1)
        acts = np.asarray(action)

        for i in range(n_envs):
            ep_id = int(active_episode_id[i])
            if ep_id < 0:
                continue

            info_i = infos[i] if isinstance(infos, (list, tuple)) else infos

            if acts.ndim == 1:
                act_i = float(acts[i])
            else:
                flat = acts[i].reshape(-1)
                act_i = float(flat[0]) if flat.size else np.nan

            fila = dict(info_i)
            fila["episode_id"] = ep_id
            fila["action"] = act_i
            fila["reward"] = float(rewards_np[i])
            resultados.append(fila)

        # Ventana corrediza: forzar done al agotar steps
        steps_left -= 1
        forced_done = steps_left <= 0
        real_done = dones_np.astype(bool)
        done_now = np.logical_or(real_done, forced_done)

        # Recurrent policies use episode_start to reset hidden state at window boundaries.
        episode_start = done_now.copy()

        # -----------------------
        # Reset selectivo por env
        # -----------------------
        obs_next = obs2  # base
        if isinstance(obs_next, dict):
            obs_next = {k: v.copy() for k, v in obs_next.items()}
        else:
            obs_next = obs_next.copy()

        for i in range(n_envs):
            if not done_now[i]:
                continue

            # Cerró un episodio activo
            if active_episode_id[i] >= 0:
                finished += 1

            if next_episode_id < n_eval_episodes:
                start_week = next_episode_id * stride_weeks
                # Reset manual -> Obs CRUDA
                obs_i, _info = vec_env.env_method("reset", indices=i, options={"start_week": start_week})[0]
                
                # CORRECCION CRITICA: normalizar manualmente
                obs_i = _try_normalize_obs(vec_env, obs_i)
                
                active_episode_id[i] = next_episode_id
                next_episode_id += 1
                steps_left[i] = window_weeks
            else:
                # Lo dejo inactivo
                obs_i, _info = vec_env.env_method("reset", indices=i)[0]
                # También normalizar aquí por consistencia
                obs_i = _try_normalize_obs(vec_env, obs_i)
                
                active_episode_id[i] = -1
                steps_left[i] = window_weeks

            # VecEnv's step output is already normalized; explicit resets are raw,
            # so normalize only the observations inserted at these boundaries.
            if isinstance(obs_next, dict):
                for k in obs_next.keys():
                    obs_next[k][i] = obs_i[k]
            else:
                obs_next[i] = obs_i

        obs = obs_next

    df_all = pd.DataFrame(resultados)
    if "tiempo" in df_all.columns:
        df_avg = df_all.groupby("tiempo", as_index=False).mean(numeric_only=True)
    else:
        df_avg = df_all.copy()

    return df_avg, df_all

def _stack_obs(obs_list):
    first = obs_list[0]
    if isinstance(first, dict):
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in first.keys()}
    return np.stack(obs_list, axis=0)