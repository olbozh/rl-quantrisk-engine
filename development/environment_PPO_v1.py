import gym
from gym import spaces
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler



class TradingEnv(gym.Env):
    def __init__(self, df):
        super(TradingEnv, self).__init__()

        # Параметры среды
        self.df = df
        self.reward_range = (-np.inf, np.inf)
        self.initial_balance = 10000
        self.max_single_trade = 100000
        self.max_leverage = 10
        self.commission_per_trade = 0.0075

        # Нормализация данных
        scaler = StandardScaler()
        self.df.loc[:, :] = scaler.fit_transform(self.df)

        # Инициализация состояний
        self.reset()

        # Действия и наблюдения
        self.action_space = spaces.Box(low=-1, high=1, shape=(7,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(len(df.columns),), dtype=np.float32)

    def reset(self):
        # Сброс счета и позиций
        self.balance = self.initial_balance
        self.positions = []
        self.current_step = 0
        self.leverage = 1.0
        self.take_profit = None
        self.stop_loss = None

        # Инициализация состояния
        self.state = self.df.iloc[self.current_step].to_numpy()

        return self.state

    def step(self, action):
        # Увеличить шаг
        self.current_step += 1

        # Обновить состояния стоп-лосса и тейк-профита
        self.take_profit = action[2] if action[2] > 0 else None
        self.stop_loss = action[3] if action[3] > 0 else None

        # Рассчитать комиссию
        commission = max(min(self.balance * self.commission_per_trade, action[1]), 1)

        # Применить действие
        self.leverage = action[1]
        if -0.02 <= action[0] <= 0.02:  # воздержание от действий
            pass
        elif action[0] > 0:  # покупка
            volume = min(self.balance, action[0] * self.max_single_trade)
            self.balance -= volume + commission
            self.positions.append(volume)
        elif action[0] < 0:  # продажа
            volume = min(sum(self.positions), abs(action[0]) * self.max_single_trade)
            self.balance += volume - commission
            self.positions.remove(volume)

        # Обновить состояние
        self.state = self.df.iloc[self.current_step].to_numpy()

        # Рассчитать вознаграждение
        reward = self.calculate_reward(action)

        # Проверить на банкротство
        done = self.balance <= 0.6 * self.initial_balance

        return self.state, reward, done, {}

    def calculate_reward(self, action):
        # Ваша функция награды с использованием заданных гиперпараметров
        alpha = 0.01
        gamma = 0.01
        delta = 0.01
        Z = 0.01
        mu = 1e-8
        d = 0.99  # фактор дисконтирования
        I_t = 1 if len(self.positions) == 0 else 0
        R_t = self.balance - self.initial_balance  # прибыль
        W_t = sum(self.positions)  # размер открытой позиции
        L_t = self.leverage  # кредитное плечо
        C_t = max(min(self.balance * self.commission_per_trade, action[1]), 1)  # комиссия
        D_t = max(0, self.initial_balance - self.balance)  # максимальное проседание
        S_t = np.std([self.initial_balance, self.balance])  # стандартное отклонение прибыльности

        reward = alpha * ((R_t + W_t) * L_t - C_t) / (D_t + mu) * d ** self.current_step - gamma * L_t - delta * R_t / (
                    S_t + mu) + I_t * Z
        return reward

    def render(self):
        print(
            f"Balance: {self.balance}, Open positions: {len(self.positions)}, Leverage: {self.leverage}, Take profit: {self.take_profit}, Stop loss: {self.stop_loss}")
        print(f"Current state: {self.state}")
