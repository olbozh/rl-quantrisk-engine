import gym
from gym import spaces
import numpy as np
import pandas as pd
import os
from typing import Optional, Tuple


class TradingEnvConfig:
    def __init__(self):
        self.initial_balance = 10000
        self.bankruptcy_limit = 0.2 * self.initial_balance
        self.max_single_trade = 100000
        self.max_leverage = 10
        self.commission_fixed = 0.0075
        self.commission_min = 1
        self.commission_max_percent = 0.01
        self.alpha = 0.1
        self.gamma = 0.99
        self.eta = 0.01
        self.delta = 0.01
        self.mu = 1e-8
        self.Z = 0.1
        self.n = 5  # Number of steps for computing standard deviation
        self.normalization = "log_return"  # Can be "log_return" or "mean_std"


class TradingEnv(gym.Env):
    def __init__(self, df, config, data_folder):
        super(TradingEnv, self).__init__()

        self.df = df
        self.config = config
        self.reward_range = (-np.inf, np.inf)

        # Path to save the training info
        self.save_path = os.path.join(data_folder, 'training_info.parquet')

        self.training_info = pd.DataFrame(columns=[
            'datetime', 'step', 'balance', 'reward', 'done',
            'position', 'leverage', 'take_profit', 'stop_loss',
            'close_reason'
        ])

        # Normalize the data
        if self.config.normalization == "log_return":
            self.df_scaled = self.normalize_using_log_return(self.df.copy())
            self.starting_step = 1
        elif self.config.normalization == "mean_std":
            self.df_scaled = (self.df - self.df.rolling(self.config.n).mean()) / self.df.rolling(self.config.n).std()
            self.starting_step = self.config.n
        else:
            raise ValueError("Invalid normalization method")

        # Action and observation spaces
        self.action_space = spaces.Box(low=-1, high=1, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.df_scaled.shape[1],), dtype=np.float32)

        # Internal state
        self.current_step = 0
        self.done = False
        self.balance = self.config.initial_balance
        self.position = None
        self.trade_count = 0
        self.position_entry_price = 0
        self.liquidated = False


    def normalize_using_log_return(self, df):
        """Нормализует датафрейм, используя логарифмическую доходность."""
        df[df <= 0] = 1e-9
        df_normalized = np.log(df / df.shift(1))
        df_normalized.drop(df.index[:1], inplace=True)  # Удаление только первой строки

        df_normalized.replace([np.inf, -np.inf], np.nan, inplace=True)
        df_normalized.fillna(0.0, inplace=True)
        df_normalized.interpolate(inplace=True)
        return df_normalized

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
        """Сбрасывает среду к начальному состоянию."""
        self.current_step = self.starting_step
        self.done = False
        self.balance = self.config.initial_balance
        self.position = None
        self.trade_count = 0
        self.position_entry_price = 0
        self.liquidated = False  # Добавим сброс флага ликвидации

        # Возвращаем нормализованные данные текущего шага и пустой словарь информации
        return self.df_scaled.iloc[self.current_step].values, {}

    def calculate_commission(self, trade_value):
        commission = trade_value * self.config.commission_fixed
        commission = max(self.config.commission_min, commission)
        commission = min(self.config.commission_max_percent * trade_value, commission)
        return commission

    def calculate_drawdown(self, position_type):
        if position_type == "short":
            return (self.df['high'].iloc[self.current_step] - self.position_entry_price) * abs(self.position)
        elif position_type == "long":
            return (self.position_entry_price - self.df['low'].iloc[self.current_step]) * abs(self.position)
        return 0

    def check_for_liquidation(self):
        """
        Проверяет условия для ликвидации и, при необходимости
        производит ликвидацию позиции, устанавливая позицию в None и устанавливая флаг liquidated в True.
        """
        if self.balance <= self.config.bankruptcy_limit:
            self.position = None
            self.liquidated = True
            self.done = True  # Завершаем эпизод, так как произошла ликвидация

    def flush_training_info_to_disk(self):
        if os.path.exists(self.save_path):
            # If file exists, append without headers
            self.training_info.to_parquet(self.save_path, index=False, mode='a', compression='gzip')
        else:
            # Else, create new file with headers
            self.training_info.to_parquet(self.save_path, index=False, compression='gzip')
        # Clear the buffer
        self.training_info = pd.DataFrame(columns=[
            'datetime', 'step', 'balance', 'reward', 'done',
            'position', 'leverage', 'take_profit', 'stop_loss',
            'close_reason'
        ])


    def step(self, action):
        self.current_step += 1

        if self.current_step >= len(self.df) - 1:
            self.done = True

        prev_balance = self.balance

        # Extract the action values
        leverage, trade_volume, take_profit, stop_loss = action

        # Correct the range for leverage and round it to nearest integer
        leverage = np.clip(leverage, 0, 1)  # This ensures leverage is between 0 and 1
        leverage = round(leverage * self.config.max_leverage)

        # Check for no-trade zone
        if -0.02 <= trade_volume <= 0.02:
            trade_volume = 0

        # Apply actions
        trade_volume = self.balance * trade_volume
        if abs(trade_volume) * leverage > self.config.max_single_trade:
            trade_volume = np.sign(trade_volume) * self.config.max_single_trade / leverage

        # Calculate commission and update balance
        if trade_volume * np.sign(self.position or 0) < 0:  # If the action is to reverse the position
            commission = self.calculate_commission(
                abs(trade_volume)) * 2  # Double commission for closing one position and opening another
        else:
            commission = self.calculate_commission(abs(trade_volume))

        self.balance -= commission

        # Apply trade logic (for now, just updating the balance based on the trade volume)
        self.balance += trade_volume

        # Update position
        if trade_volume != 0:
            self.position = trade_volume

        # Handling take-profit and stop-loss
        if self.position:
            if take_profit > 0 and self.df['Close'].iloc[self.current_step] >= self.position_entry_price + take_profit:
                self.position = None
            elif stop_loss > 0 and self.df['Close'].iloc[self.current_step] <= self.position_entry_price - stop_loss:
                self.position = None

        # Check for bankruptcy
        self.check_for_liquidation()

        # Calculate the reward using the provided formula
        R_t = self.balance - prev_balance
        C_t = commission
        D_t = self.calculate_drawdown("long" if self.position > 0 else "short") if self.position else 0
        W_t = trade_volume
        S_t = np.std([self.df['Close'].iloc[self.current_step - i] for i in range(self.config.n)])
        I_t = 1 if self.position is None else 0
        reward = self.config.alpha * (((R_t + W_t) * leverage - C_t) / (D_t + self.config.mu)) * (self.config.gamma ** self.current_step) - self.config.eta * leverage - self.config.delta * R_t / (S_t + self.config.mu) + I_t * self.config.Z

        # Calculate performance metrics
        max_drawdown = D_t / prev_balance if prev_balance else 0
        performance_info = {
            "balance": self.balance,
            "max_drawdown": max_drawdown,
            "trade_count": self.trade_count,
            'leverage': leverage,
            'trade_volume': trade_volume,
            'take_profit': take_profit if take_profit > 0 else None,
            'stop_loss': stop_loss if stop_loss > 0 else None
        }


        self.training_info = self.training_info.append({
            'datetime': self.df.index[self.current_step],  # Assuming the index of df is a datetime
            'step': self.current_step,
            'balance': self.balance,
            'reward': reward,
            'done': self.done,
            'position': 'long' if trade_volume > 0 else 'short' if trade_volume < 0 else 'hold',
            'leverage': leverage,
            'take_profit': take_profit,
            'stop_loss': stop_loss,
            'close_reason': 'liquidation' if self.liquidated else (
                'take_profit' if take_profit > 0 and self.df['Close'].iloc[self.current_step] >= self.position_entry_price + take_profit else
                'stop_loss' if stop_loss > 0 and self.df['Close'].iloc[self.current_step] <= self.position_entry_price - stop_loss else
                'model'
            )
        }, ignore_index=True)

        # Save buffered data to parquet every 1000 steps
        if len(self.training_info) >= 1000:
            self.flush_training_info_to_disk()

        return self.df_scaled.iloc[self.current_step].values, reward, self.done, performance_info

    def render(self, mode='human'):
        pass

    def close(self):
        # Save any remaining data in buffer to disk when environment is closed
        if not self.training_info.empty:
            self.flush_training_info_to_disk()



