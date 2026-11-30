# src/utils/hparam_tuning.py

import optuna
import numpy as np
import pandas as pd
from pathlib import Path 
from stable_baselines3.common.callbacks import BaseCallback   
from src.rl_algorithms import PPOAgent, A2CAgent, QLearningAgent
from src.utils.paths import timestamp

class TrialPruningCallback(BaseCallback):
    """
    Callback de Optuna para podar (prune) trials no prometedores.
    """

    def __init__(self, trial: optuna.trial.Trial, monitor: str = "rollout/ep_rew_mean", verbose: int = 0):
        """Create a callback that reports rollout metrics to an Optuna trial.

        Args:
            trial: Active Optuna trial to report and potentially prune.
            monitor: Stable-Baselines3 logger key to observe.
            verbose: Callback verbosity level.
        """
        super().__init__(verbose)
        self.trial = trial
        self.monitor = monitor

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        # PPO actualiza las métricas al final del rollout
        # Accedemos al logger interno de SB3
        if self.logger and self.monitor in self.logger.name_to_value:
            value = self.logger.name_to_value[self.monitor]
            
            # Reportar a Optuna
            self.trial.report(value, self.num_timesteps)
            
            # Verificar si se debe podar
            if self.trial.should_prune():
                message = f"Trial {self.trial.number} pruned at step {self.num_timesteps} with value {value}"
                if self.verbose > 0:
                    print(message)
                raise optuna.TrialPruned(message)

class HyperparameterTuner:
    def __init__(self, alg, deterministico=0, seed=42):
        """Configure an Optuna study and create its CSV output location.

        Args:
            alg: Agent identifier (``"ppo"``, ``"a2c"``, or ``"ql"``).
            deterministico: ``1`` selects deterministic inflows.
            seed: Seed passed to constructed agents.
        """
        self.alg = alg
        self.deterministico = deterministico
        self.seed = seed
        self.log_file = Path(f"results/tuning/{self.alg}_tuning_{timestamp()}.csv")
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def objective(self, trial):
        """Train and validate one trial; return negative mean thermal cost."""
        # Sugerir Hiperparámetros
        hparams = self._get_suggestions(trial)

        # Instanciar y Entrenar
        agent = self._create_agent()

        try:
            if self.alg == "ql":
                # Q-Learning manual: Pasamos el trial directo
                agent.train(total_episodes=1500, hparams=hparams, trial=trial)
            else:
                # PPO / A2C (SB3): Usamos el callback manual
                pruning_callback = TrialPruningCallback(trial, monitor="rollout/ep_rew_mean")
                agent.train(total_episodes=1000, hparams=hparams, extra_callback=pruning_callback)


            # --- EVALUACIÓN ROBUSTA MULTI-SEMILLA ---
            # Definimos un set de semillas fijas para validar todos los trials por igual
            semillas_validacion = [101, 202, 303]
            costos_semillas = []

            for seed in semillas_validacion:
                df_avg, df_all = agent.evaluate(n_eval_episodes=15, eval_seed=seed)
                
                # Calculamos el costo térmico promedio de esta semilla
                costo_medio_seed = df_all.groupby("episode_id")["costo_termico"].sum().mean()
                costos_semillas.append(costo_medio_seed)

            # El score final es el PROMEDIO de los costos de todas las semillas
            # Lo pasamos en negativo porque Optuna busca MAXIMIZAR (y queremos el menor costo)
            costo_termico_global = float(np.mean(costos_semillas))
            score = -costo_termico_global
            
            self._save_trial(trial.number, hparams, score)
            return score

        except optuna.TrialPruned:
            raise

    def _get_suggestions(self, trial):
        if self.alg == "ppo":
            return {
                "learning_rate": trial.suggest_float("learning_rate", 1e-6, 1e-4, log=True),
                "gamma": trial.suggest_float("gamma", 0.98, 0.9999, log=False),
                "n_steps": trial.suggest_categorical("n_steps", [78, 156]),
                "ent_coef": trial.suggest_float("ent_coef", 1e-8, 1e-2, log=True),
            }
        elif self.alg == "a2c":
            return {
                "learning_rate": trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True),
                "gamma": trial.suggest_float("gamma", 0.9, 0.9999, log=True),
                "n_steps": trial.suggest_categorical("n_steps", [78, 156]),
            }
        elif self.alg == "ql":
            return {
                "alpha": trial.suggest_float("alpha", 1e-4, 1e-1, log=True),
                "gamma": trial.suggest_float("gamma", 0.8, 0.9999, log=True),
                "epsilon": trial.suggest_float("epsilon", 1e-3, 0.1, log=True),
            }       

    def _create_agent(self):
        if self.alg == "ppo": return PPOAgent(deterministico=self.deterministico, seed=self.seed)
        if self.alg == "a2c": return A2CAgent(deterministico=self.deterministico, seed=self.seed)
        return QLearningAgent(deterministico=self.deterministico, seed=self.seed)

    def _save_trial(self, number, params, score):
        data = {"trial": number, "score": score, **params}
        df = pd.DataFrame([data])
        df.to_csv(self.log_file, mode='a', header=not self.log_file.exists(), index=False)

    def tune(self, n_trials=50):
        """Run a maximizing Optuna study with median pruning.

        Args:
            n_trials: Number of trials to execute.
        """
        # Pruning (MedianPruner detiene trials por debajo de la mediana)
        study = optuna.create_study(
            direction="maximize", 
            pruner=optuna.pruners.MedianPruner()
        )
        study.optimize(self.objective, n_trials=n_trials)
        print(f"Mejor score: {study.best_value} con params: {study.best_params}")