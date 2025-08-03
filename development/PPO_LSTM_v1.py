
from environment_PPO_v3 import TradingEnv,TradingEnvConfig

import pandas as pd
import ray
from ray import tune
from ray.rllib.agents.ppo import PPOTrainer
from ray.tune.logger import pretty_print



ray.init()
trading_config = TradingEnvConfig()

# Загрузите ваш датасет
df = pd.read_csv('/Users/olbozh/Ai_database/ABSOLUT(with indicators)_stocks-and-etfs-market-data/ABSOLUT(with indicators)_stocks/aaba.us_norm.csv')


rllib_config = {
    "env": TradingEnv,  # ваша торговая среда
    "model": {
        "use_lstm": True,
        "max_seq_len": 120,
        "lstm_cell_size": 256,
        "lstm_use_prev_action": True,
        "lstm_use_prev_reward": True,
    },
    "lr": 1e-4,
    "gamma": 0.99,
    "train_batch_size": 4000,  # Можно настроить размер минибатча
    "sgd_minibatch_size": 200,  # Размер минибатча для SGD
    "num_sgd_iter": 30,  # Количество итераций SGD за одну оптимизацию
    "vf_loss_coeff": 0.5,
    "clip_rewards": True,
    "clip_actions": False,
    "num_workers": 2,  # Количество параллельных рабочих
}

stop = {
    "training_iteration": 100,  # Количество итераций обучения
}

results = tune.run(
    PPOTrainer,
    config=rllib_config,
    stop=stop,
    checkpoint_at_end=True,
    verbose=2,
)



