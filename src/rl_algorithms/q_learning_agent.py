# src/rl_algorithms/qlearning_agent.py

from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import pandas as pd

from src.utils.paths import (
    timestamp,
    mode_tag,
    training_paths,
)
from src.utils.io import (
    save_q_table,
    load_q_table,
)
from src.environment.env_factory import make_train_env, make_eval_env
from src.evaluation.eval_outputs import save_eval_outputs
from src.environment.utils_tabular import politica_optima
from src.evaluation.eval_config import build_eval_header_from_env
from src.utils.callbacks import LiveRewardPlotter

import optuna

class QLearningAgent:
    """
    Clase para entrenar y evaluar Q-Learning tabular en el entorno Hydro-Thermal Tabular.
    """
    def __init__(self, modo="ql", deterministico=0, seed=None):
        """Create a tabular agent.

        Args:
            modo: Algorithm label used when naming saved artifacts.
            deterministico: ``1`` selects deterministic inflows.
            seed: Optional environment random seed.
        """
        self.alg = modo
        self.env = None
        self.Q = None
        self.deterministico = deterministico
        self.seed = seed

    def train(self, total_episodes=3000, hparams=None, trial=None):
        """Train a Q-table and save it under the configured results directory.

        Args:
            total_episodes: Number of episodes to train.
            hparams: Accepted for compatibility with the tuning interface;
                the current training implementation uses fixed hyperparameters.
            trial: Optional Optuna trial used to report rewards and prune runs.
        """
        print("Comienzo de entrenamiento Q-learning...")
        t0 = time.perf_counter()

        self.env = make_train_env("ql", deterministico=self.deterministico, seed=self.seed)
        inner = self.env.unwrapped

        # Hiperparámetros: usar sugerencias de Optuna o valores por defecto
        self.alpha = hparams.get("alpha", 0.001) if hparams else 0.001
        self.gamma = hparams.get("gamma", 0.99) if hparams else 0.99
        self.epsilon = hparams.get("epsilon", 0.01) if hparams else 0.01

        # hiperparametros hallados por optuna (hardcodeados!)
        self.alpha = 0.0069059394803614
        self.gamma = 0.9974407281619924
        self.epsilon = 0.0817594479135859

        # Inicializar Q en el agente
        n_states = inner.observation_space.n
        n_actions = inner.action_space.n
        self.Q = np.zeros((n_states, n_actions), dtype=np.float32)

        modo_ent = inner.MODO
        fecha = timestamp()
        mode_tag_str = mode_tag(self.deterministico, modo_ent, multiple_seeds=False)

        paths = training_paths(self.alg, fecha, mode_tag_str)
        qtable_path = paths["model_path"]
        fig_path = paths["fig_path"]

        plotter = LiveRewardPlotter(window=100, refresh_every=10, filename=str(fig_path))

        comienzo_ultimos_100 = False
        reward_ultimos_100_episodios = 0.0

        rewards_window = [] # Para calcular el promedio móvil

        for episode in range(total_episodes):
            if episode % 100 == 0:
                print(f"Episodio: {episode}")

            if episode == total_episodes - 100:
                comienzo_ultimos_100 = True

            obs, _info = self.env.reset()
            idx = int(obs)

            done = False
            reward_episodio = 0.0

            while not done:
                if np.random.rand() < self.epsilon:
                    a = np.random.randint(n_actions)
                else:
                    a = int(np.argmax(self.Q[idx]))

                next_obs, reward, terminated, truncated, _info = self.env.step(a)
                done = bool(terminated or truncated)
                next_idx = int(next_obs)

                self.Q[idx, a] += self.alpha * (
                    reward + self.gamma * np.max(self.Q[next_idx]) - self.Q[idx, a]
                )

                reward_episodio += float(reward)
                idx = next_idx

            # --- LÓGICA DE OPTUNA (PRUNING) ---
            if trial is not None:
                rewards_window.append(reward_episodio)
                if len(rewards_window) > 100: rewards_window.pop(0)
                        
                # Reportar cada 50 episodios para no saturar
                if (episode + 1) % 50 == 0:
                    avg_reward = np.mean(rewards_window)
                    trial.report(avg_reward, episode)
                            
                    if trial.should_prune():
                        raise optuna.TrialPruned()    
            
            if comienzo_ultimos_100:
                reward_ultimos_100_episodios += float(reward_episodio)

            plotter.update(reward_episodio)

        plotter.close()
        print("La recompensa acumulada promedio de los ultimos 100 episodios en training fue:", reward_ultimos_100_episodios/100)
        save_q_table(self.Q, qtable_path)

        dt = (time.perf_counter() - t0) / 60
        print(f"Entrenamiento Q-learning completado en {dt:.2f} minutos")

    def load(self, qtable_path: Path, mode_eval="historico"):
        """Load a saved Q-table and construct its evaluation environment.

        Args:
            qtable_path: Path to the saved ``.npy`` table.
            mode_eval: Stochastic evaluation inflow mode.

        Returns:
            The initialized evaluation environment.
        """
        print(f"Cargando Q-table desde {qtable_path}...")
        self.Q = load_q_table(qtable_path)
        print("Q-table cargada.")

        self.env = make_eval_env("ql", modo=mode_eval, deterministico=self.deterministico, seed=self.seed)
        return self.env

    def evaluate(self, n_eval_episodes=114, num_pasos=None, mode_eval="historico", eval_seed=None, multiple_seeds=False):
        """Evaluate the greedy policy and save summary and scenario CSV files.

        Args:
            n_eval_episodes: Number of evaluation episodes.
            num_pasos: Maximum steps per episode; defaults to the environment horizon.
            mode_eval: Stochastic evaluation inflow mode.
            eval_seed: Optional seed for evaluation.
            multiple_seeds: Mark the output as part of a multi-seed run.

        Returns:
            Per-time-step average results and all collected step records.
        """
        if self.env is None or self.Q is None:
            raise RuntimeError("Primero cargar o entrenar el agente Q-learning.")

        inner = self.env.unwrapped

        current_seed = eval_seed if eval_seed is not None else self.seed

        if current_seed is not None:
             inner.reset(seed=current_seed)

        if self.deterministico == 0 and hasattr(inner, "MODO"):
            if inner.MODO != mode_eval:
                print(f"[INFO] Cambiando modo del entorno de '{inner.MODO}' a '{mode_eval}' para evaluación.")
                inner.MODO = mode_eval

        if num_pasos is None:
            num_pasos = inner.T_MAX + 1

        if self.deterministico == 0:
            print("Evaluando con modo:", mode_eval)

        # Ajuste por histórico
        reset_con_start_week = (self.deterministico == 0 and mode_eval == "historico")
        if reset_con_start_week:
            max_start = len(inner.datos_historicos) - inner.T_MAX
            max_eps = (max_start // 52) + 1
            if n_eval_episodes > max_eps:
                print(f"[WARN] n_eval_episodes={n_eval_episodes} > max={max_eps}. Ajustando.")
                n_eval_episodes = max_eps

        hdr = build_eval_header_from_env(env=self.env, mode_eval=mode_eval, multiple_seeds=multiple_seeds)

        print("Iniciando evaluación Q-learning...")

        politica = politica_optima(self.Q)
        resultados = []

        for ep in range(n_eval_episodes):
            reset_opts = {"start_week": 52 * ep} if reset_con_start_week else None

            obs, info = self.env.reset(options=reset_opts)
            idx = int(obs)

            for _ in range(num_pasos):
                action = int(politica[idx])

                next_obs, reward, terminated, truncated, info = self.env.step(action)
                done = bool(terminated or truncated)

                fila = dict(info)
                fila["episode_id"] = ep
                fila["action"] = action
                fila["reward"] = float(reward)
                resultados.append(fila)

                idx = int(next_obs)
                if done:
                    break

        df_all = pd.DataFrame(resultados)
        df_avg = df_all.groupby("tiempo", as_index=False).mean(numeric_only=True) if "tiempo" in df_all.columns else df_all

        reward_total, _, _ = save_eval_outputs(
            df_avg,
            df_all,
            alg=self.alg,
            fecha=hdr.fecha,
            mode_tag_str=hdr.mode_tag_str,
            estados_cols=[
                "volumen_discreto",
                "hidrologia",
                "tiempo",
                "aportes",
                "vertimiento",
                "volumen_turbinado",
            ],
            n_eval_episodes=n_eval_episodes,
        )

        print(f"Recompensa total en evaluación Q-learning: {reward_total:.2f}")
        return df_avg, df_all
    
    def evaluate_multiple_seed(
        self,
        n_eval_episodes=114,
        mode_eval="historico",
        seeds=None
    ): 
        """Evaluate the greedy policy for each supplied seed and aggregate results.

        Args:
            n_eval_episodes: Number of episodes to run for each seed.
            mode_eval: Stochastic evaluation inflow mode.
            seeds: Required collection of evaluation seeds.

        Returns:
            Aggregated average results and step records across seeds.
        """
        resultados = {}
        if seeds is None: 
            raise ValueError("Se debe proporcionar una lista de semillas para la evaluación múltiple.")

        for seed in seeds:
            print(f"\nEvaluando con semilla: {seed}")
            df_avg, df_all = self.evaluate(
                n_eval_episodes=n_eval_episodes,
                mode_eval=mode_eval,
                eval_seed=seed,
                multiple_seeds=True
            )
            resultados[seed] = (df_avg, df_all)

        list_df_avg = [res[0] for res in resultados.values()]
        list_df_all = [res[1] for res in resultados.values()]

        def aggregate_dataframes(df_list):
            # Concatenamos todos los DFs uno sobre otro
            df_concat = pd.concat(df_list)
            
            # Agrupamos por el índice (asumiendo que el índice representa el paso de tiempo/episodio)
            grouped = df_concat.groupby(df_concat.index)
            
            cols_continuas = ["volumen","volumen_turbinado", "energia_hidro", "energia_eolica",
                                   "energia_solar", "energia_biomasa", "energia_renovable", "energia_termico_bajo", "energia_termico_alto", "energia_exportada",
                                   "costo_termico", "ingreso_exportacion", "demanda", "demanda_residual", "fraccion_turbinado", "qt_max_fisico", "energia_hidro_max_frac",
                                   "energia_hidro_obj", "aportes", "vertimiento", "reward"]

            cols_discretas = ["volumen_discreto", "action", "hidrologia", "tiempo", "episode_id"]

            def custom_round_rule(series):
                rounded_val = int(series.mean().round())
                return 19 if rounded_val == 20 else rounded_val

            # Diccionario de agregación
            reglas = {col: 'mean' for col in cols_continuas}

            for col in cols_discretas:
                # La moda puede devolver múltiples valores, tomamos el primero [0]
                reglas[col] = lambda x: x.mode().iloc[0] if not x.mode().empty else None

            return grouped.agg(reglas)
        
        # Calcular los promedios/modas de cada columna para cada paso de tiempo/episodio
        df_avg_mean = aggregate_dataframes(list_df_avg)
        df_all_mean = aggregate_dataframes(list_df_all)

        # Guardar resultados
        hdr = build_eval_header_from_env(env=self.env, mode_eval=mode_eval, multiple_seeds=True)

        reward_total, _, _ = save_eval_outputs(
            df_avg_mean,
            df_all_mean,
            alg=self.alg,
            fecha=hdr.fecha,
            mode_tag_str=f"{hdr.mode_tag_str}_promedio_seeds",
            estados_cols=[
                "volumen_discreto",
                "hidrologia",
                "tiempo",
                "aportes",
                "vertimiento",
                "volumen_turbinado",
            ],
            n_eval_episodes=n_eval_episodes,
        )
            
        print(f"\nRecompensa total promedio en evaluación múltiple Q-learning: {reward_total:.2f}")    
        return df_avg_mean, df_all_mean