import gym
from gym import spaces
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


class TradingEnv(gym.Env):
    def __init__(self, df):
        super(TradingEnv, self).__init__()

        # Environment parameters
        self.df = df
        self.reward_range = (-np.inf, np.inf)
        self.initial_balance = 10000
        self.bankruptcy_limit = 0.4 * self.initial_balance
        self.max_single_trade = 100000
        self.max_leverage = 10
        self.commission_fixed = 0.0075
        self.commission_min = 1
        self.commission_max_percent = 0.01

        # Normalizing the data
        self.scaler = StandardScaler()
        self.df_scaled = self.df.copy()
        self.df_scaled.iloc[:, :] = self.scaler.fit_transform(self.df)

        # Action and observation spaces
        self.action_space = spaces.Box(low=-1, high=1, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.df_scaled.shape[1],), dtype=np.float32)

        # Internal state
        self.current_step = 0
        self.done = False
        self.balance = self.initial_balance
        self.position = None
        self.trade_count = 0
        self.position_entry_price = 0

        # Hyperparameters for the reward function
        self.alpha = 0.1
        self.gamma = 0.99
        self.eta = 0.01
        self.delta = 0.01
        self.mu = 1e-8
        self.Z = 0.1
        self.n = 5  # Number of steps for computing standard deviation

    def reset(self):
        self.current_step = 0
        self.done = False
        self.balance = self.initial_balance
        self.position = None
        self.trade_count = 0
        self.position_entry_price = 0
        return self.df_scaled.iloc[self.current_step].values

    def calculate_commission(self, trade_value):
        commission = trade_value * self.commission_fixed
        commission = max(self.commission_min, commission)
        commission = min(self.commission_max_percent * trade_value, commission)
        return commission

    def calculate_drawdown(self, position_type):
        if position_type == "short":
            return (self.df['High'].iloc[self.current_step] - self.position_entry_price) * abs(self.position)
        elif position_type == "long":
            return (self.position_entry_price - self.df['Low'].iloc[self.current_step]) * abs(self.position)
        return 0

    def step(self, action):
        self.current_step += 1

        if self.current_step >= len(self.df) - 1:
            self.done = True

        prev_balance = self.balance

        # Extract the action values
        leverage, trade_volume, take_profit, stop_loss = action

        # Correct the range for leverage and round it to nearest integer
        leverage = np.clip(leverage, 0, 1)  # This ensures leverage is between 0 and 1
        leverage = round(leverage * self.max_leverage)

        # Check for no-trade zone
        if -0.02 <= trade_volume <= 0.02:
            trade_volume = 0

        # Apply actions
        trade_value = self.balance * trade_volume
        if abs(trade_value) * leverage > self.max_single_trade:
            trade_value = np.sign(trade_value) * self.max_single_trade / leverage

        # Calculate commission and update balance
        commission = self.calculate_commission(trade_value)
        self.balance -= commission

        # Apply trade logic (for now, just updating the balance based on the trade volume)
        self.balance += trade_value

        # Handling take-profit and stop-loss
        if self.position:
            if take_profit > 0 and self.df['Close'].iloc[self.current_step] >= self.position_entry_price + take_profit:
                self.position = None
            elif stop_loss > 0 and self.df['Close'].iloc[self.current_step] <= self.position_entry_price - stop_loss:
                self.position = None

        # Check for bankruptcy
        if self.balance <= self.bankruptcy_limit:
            self.done = True

        # Calculate the reward using the provided formula
        R_t = self.balance - prev_balance
        C_t = commission
        D_t = self.calculate_drawdown("long" if self.position > 0 else "short") if self.position else 0
        W_t = trade_value
        S_t = np.std([self.df['Close'].iloc[self.current_step - i] for i in range(self.n)])
        I_t = 1 if self.position is None else 0
        reward = self.alpha * (((R_t + W_t) * leverage - C_t) / (D_t + self.mu)) * (self.gamma ** self.current_step) - self.eta * leverage - self.delta * R_t / (S_t + self.mu) + I_t * self.Z

        # Calculate performance metrics
        max_drawdown = D_t / prev_balance if prev_balance else 0
        performance_info = {
            "balance": self.balance,
            "max_drawdown": max_drawdown,
            "trade_count": self.trade_count
        }

        return self.df_scaled.iloc[self.current_step].values, reward, self.done, performance_info

    def render(self, mode='human'):
        pass

    def close(self):
        pass
