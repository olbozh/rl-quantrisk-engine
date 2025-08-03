# import gym
from gym import spaces
import numpy as np
import pandas as pd
# import os
# from typing import Optional, Tuple
# import pyarrow      # ДОЛЖЕН ОСТАВАТЬСЯ ДЛЯ ТЕСТА РАБОТЫ С++
# import fastparquet      # ДОЛЖЕН ОСТАВАТЬСЯ ДЛЯ ТЕСТА РАБОТЫ С++


class TradingEnv:
    def __init__(self, dataframe_path, balance=1000):
        self.df = pd.read_csv(dataframe_path)
        self.n = 10  # Number of steps for computing standard deviation ("mean_std")
        self.method = "mean_std"
        self.df_scaled = self.normalization(self.method)   # "log_return" или "mean_std"
        self.sequence_length = 60  # Определяет длину последовательности наблюдений

        # Internal state - первичные состояния
        self.current_step = self.sequence_length if self.method == "log_return" else self.sequence_length + self.n
        # self.current_step = self.sequence_length
        self.max_leverage = 10
        self.max_single_margin = 10000

        self.balance = balance
        # self.bankruptcy_limit = 0.9 * self.balance         # TODO: НУЖНО ИНТЕГРИРОВАТЬ В ЛОГИКУ self.bankruptcy_limit

        self.position = "Hold"
        self.margin = 0
        self.position_size = 0
        self.liquidation_price = 0
        self.trade_volume = 0
        self.leverage = 1  # Default leverage
        self.status = "Safe"
        self.done = False
        self.open_deal_price = None
        self.high_price = None
        self.low_price = None

        # Пространства действий, наблюдений, награды
        self.action_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(self.sequence_length, self.df_scaled.shape[1]),
                                            dtype=np.float32)   # -1 to exclude datetime
        self.reward_range = (-np.inf, np.inf)

        self.training_data = pd.DataFrame(
            columns=["Reward", "Balance", "Position", "Margin", "Liquidation Price", "Position Size", "Open deal Price",
                     "Status"])

        # TODO: Добавить логику сохранения процесса обучения для анализа
        # self.steps_since_last_save = 0 #как первый шаг для сохранения данных об обучении
        # # Путь и колонки для сохранения данных об обучении:
        # self.save_path = os.path.join(data_folder, 'training_info_mod.csv')
        # self.training_info = pd.DataFrame(columns=[
        #     'datetime', 'step', 'balance', 'reward', 'done',
        #     'position', 'leverage', 'take_profit', 'stop_loss',
        #     'close_reason'])

    """ Блок нормализации данных: """

    def normalize_log_return(self):
        # Выбор столбцов для нормализации (все столбцы, кроме 'datetime')
        cols_to_normalize = self.df.columns[1:]
        df_normalized = self.df.copy()

        # Добавление смещения 1e-9 к данным перед применением логарифма
        epsilon = 1e-9
        df_normalized[cols_to_normalize] = np.log(
            (df_normalized[cols_to_normalize] + epsilon) / (df_normalized[cols_to_normalize].shift(1) + epsilon))

        # Удаление первой строки
        df_normalized.drop(df_normalized.index[:1], inplace=True)

        # Замена бесконечных значений на NaN и интерполяция пропущенных значений
        df_normalized.replace([np.inf, -np.inf], np.nan, inplace=True)
        df_normalized.fillna(0.0, inplace=True)
        df_normalized.interpolate(inplace=True)

        return df_normalized

    def rolling_standardize(self):
        # Выбор столбцов для нормализации (все столбцы, кроме 'datetime')
        cols_to_normalize = self.df.columns[1:]
        df_standardized = self.df.copy()

        # Вычисляем скользящее среднее и стандартное отклонение
        rolling_mean = df_standardized[cols_to_normalize].rolling(self.n).mean()
        rolling_std = df_standardized[cols_to_normalize].rolling(self.n).std()

        # Стандартизация данных
        df_standardized[cols_to_normalize] = (df_standardized[cols_to_normalize] - rolling_mean) / rolling_std

        return df_standardized

    def normalization(self, method):
        if method == "log_return":
            with np.errstate(divide='ignore', invalid='ignore'):
                return self.normalize_log_return()
        elif method == "mean_std":
            df_standardized = self.rolling_standardize()
            # Удаление только первых n строк
            df_standardized.drop(df_standardized.index[:self.n - 1], inplace=True)
            return df_standardized
        else:
            raise ValueError(f"Invalid normalization method: {method}")



    """ Блок торговой логики: """

    def close_position(self, close_deal_price):
        """Close the current position and update the balance."""
        profit_or_loss = 0
        if self.position == "Long":
            profit_or_loss = self.position_size * (close_deal_price - self.open_deal_price) / self.open_deal_price
        elif self.position == "Short":
            profit_or_loss = self.position_size * (self.open_deal_price - close_deal_price) / self.open_deal_price
        self.balance += profit_or_loss

        self.margin = 0
        self.position_size = 0
        self.liquidation_price = 0
        self.position = "Hold"
        self.open_deal_price = None
        self.leverage = 1
        self.trade_volume = 0

        self.status = "Closed position"

    def average_entry_price(self, new_margin, new_open_price):
        """Average the entry price when adding to a position."""
        total_margin = self.margin + new_margin
        # if total_margin == 0:  # Avoid division by zero
        #     return "total_margin = 0"
        return (self.margin * self.open_deal_price + new_margin * new_open_price) / total_margin

    def calculate_liquidation_price(self, open_new_deal_price, new_leverage):
        """Calculate the liquidation price based on the position and leverage."""
        if self.position == "Long":
            self.liquidation_price = (open_new_deal_price * new_leverage) / (new_leverage + 1)
        elif self.position == "Short" and self.leverage not in [0, 1]:
            self.liquidation_price = (open_new_deal_price * new_leverage) / (new_leverage - 1)
        else:
            self.liquidation_price = 2 * open_new_deal_price
        return self.liquidation_price
    def check_liquidation_isol_margin(self):
        """ Проверка на ликвидацию, и ликвидация изолированной маржи при необходимости """
        if (self.liquidation_price != 0
                and ((self.position == "Long" and self.low_price <= self.liquidation_price)
                     or (self.position == "Short" and self.high_price >= self.liquidation_price))):
            self.balance -= abs(self.margin)

            self.margin = 0
            self.position_size = 0
            self.liquidation_price = 0
            self.position = "Hold"
            self.open_deal_price = None
            self.leverage = 1
            self.trade_volume = 0

            self.status = "Liquidated"
        else:
            self.status = "Safe"        # TODO: Тут нужно интегрировать self.bankruptcy_limit = 0.2 * self.balance

    def calculate_drawdown(self, open_new_deal_price):
        if self.position == "Short":
            return ((self.high_price - open_new_deal_price) * abs(self.margin)) / (self.balance * open_new_deal_price)
        elif self.position == "Long":
            return ((open_new_deal_price - self.low_price) * abs(self.margin)) / (self.balance * open_new_deal_price)
        return 0

    def reward(self, prev_balance, open_new_deal_price):
        R_t = self.balance - prev_balance
        D_t = self.calculate_drawdown(open_new_deal_price) if self.trade_volume != 0 else 0
        I_t = 1 if self.trade_volume == 0 else 0
        beta = 0.1
        lambda_ = 0.5
        theta = 0.5 if self.leverage > 1 else 0
        # mu = 1e-8
        Z = -0.1  # Штраф за бездействие

        reward = beta * R_t - lambda_ * D_t - theta * self.leverage + I_t * Z

        return reward

    def trade(self, high_price, low_price, close_price, new_trade_volume, new_leverage):
        """Блок: расчеты уже открытой в прошлом шаге сделки """
        new_leverage = 1 if new_leverage == 0 else 1
        prev_balance = self.balance  # Предыдущий баланс для "reward"

        self.high_price = float(high_price)
        self.low_price = float(low_price)

        # Проверка на ликвидацию, и ликвидация изолированной маржи при необходимости
        self.check_liquidation_isol_margin()

        # Закрытие открытой сделки при необходимости
        open_new_deal_price = float(close_price)    # TODO: наверное тут нужно добавить логику проскальзывания, место фичи проверить
        if (new_trade_volume < 0 and self.position == "Long") or (new_trade_volume > 0 and self.position == "Short"):
            self.close_position(open_new_deal_price)

        # Расчет награды совершенного действия
        reward = self.reward(prev_balance, open_new_deal_price)

        """ Блок: усреднение, если то же направление, или закрытие старой и открытие новой сделки """

        self.trade_volume = new_trade_volume
        available_balance = self.balance - abs(self.margin)  # Доступный баланс
        new_trade_margin = available_balance * self.trade_volume

        if abs(new_trade_margin) > self.max_single_margin:
            new_trade_margin = self.max_single_margin

        if self.trade_volume < 0:
            if self.position == "Short":  # Усреднение Short:
                self.open_deal_price = self.average_entry_price(new_margin=new_trade_margin,
                                                                new_open_price=open_new_deal_price)
                self.margin += new_trade_margin
                self.position_size = self.margin * self.leverage
                self.calculate_liquidation_price(self.open_deal_price, self.leverage)
            else:
                self.position = "Short"  # Открытие Short
                self.margin = self.balance * self.trade_volume
                self.position_size = self.margin * new_leverage
                self.open_deal_price = open_new_deal_price
                self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, new_leverage)
                self.leverage = new_leverage
        elif self.trade_volume > 0:
            if self.position == "Long":  # Усреднение Long:
                self.open_deal_price = self.average_entry_price(new_margin=new_trade_margin,
                                                                new_open_price=open_new_deal_price)
                self.margin += new_trade_margin
                self.position_size = self.margin * self.leverage
                if self.leverage not in [0, 1]:
                    self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, new_leverage)
            else:
                self.position = "Long"  # Открытие Long:
                self.margin = self.balance * self.trade_volume
                self.position_size = self.margin * new_leverage
                self.open_deal_price = open_new_deal_price
                if new_leverage not in [0, 1]:
                    self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, new_leverage)
                self.leverage = new_leverage

        self.status = "Liquidated and opened new" if self.status == "Liquidated" else self.status

        return {
            "Reward": reward,
            "Balance": self.balance,
            "Position": self.position,
            "Margin": self.margin,
            "Liquidation Price": self.liquidation_price,
            "Position Size": self.position_size,
            "Open deal Price": self.open_deal_price,
            "Status": self.status
        }



    """ Блок среды и шага: """

    def save_training_data(self, filename):
        self.training_data.to_csv(filename, index=True)

    def generate_next_state(self):
        if self.method == "log_return":
            start = max(self.current_step - self.sequence_length, 0)  # Ensure we don't go negative
            end = self.current_step  # +1 because slicing in Python is exclusive at the end
        else:
            start = max(self.current_step - self.sequence_length - self.n, 0)
            end = self.current_step - self.n
        # If there are not enough rows left, return None
        if end > len(self.df_scaled):
            self.done = True
            return
        next_state = self.df_scaled.drop(columns=["datetime"]).iloc[start:end].values
        # next_state = self.df_scaled.iloc[start:end].values

        # Ensure the shape is always (self.sequence_length, features)
        # while next_state.shape[0] < self.sequence_length:
        #     next_state = np.vstack([np.zeros((1, next_state.shape[1])), next_state])

        # Add batch dimension
        # next_state = np.expand_dims(next_state, axis=0)
        print(f"Next state shape in generate_next_state: {next_state.shape}")
        return next_state         # TODO: Перепроверить функцию, есть подозрение, что она подает неправильные данные

    # def reset(self, balance=1000, *, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, dict]:
    def reset(self, balance=1000):
        """Сбрасывает среду к начальному состоянию."""
        self.current_step = self.sequence_length if self.method == "log_return" else self.sequence_length + self.n
        self.done = False

        self.balance = balance
        self.position = "Hold"
        self.margin = 0
        self.position_size = 0
        self.liquidation_price = 0
        self.leverage = 1  # Default leverage
        self.status = "Safe"
        self.trade_volume = 0
        self.open_deal_price = None
        self.high_price = None
        self.low_price = None

        initial_state = self.generate_next_state()
        return initial_state

    def step(self, action):
        # Extract the action values
        # trade_volume, leverage, take_profit, stop_loss = action
        trade_volume, leverage = action

        # Correct the range for leverage and round it to near integer
        leverage = (leverage + 1) / 2  # This ensures leverage is between 0 and 1
        leverage = round(leverage * self.max_leverage)      # Плечо становится натуральным

        # Проверка на наличие зоны неторговли
        if abs(trade_volume) <= 0.02:
            trade_volume = 0

        # step_for_absolut = self.current_step if self.method == "log_return" else self.current_step - self.n
        step_for_absolut = self.current_step if self.method == "log_return" else self.current_step - 2
        # open_price = self.df['open'].iloc[step_for_absolut]
        high_price = self.df['high'].iloc[step_for_absolut]
        low_price = self.df['low'].iloc[step_for_absolut]
        close_price = self.df['close'].iloc[step_for_absolut]


        print(high_price)
        print(low_price)
        print(close_price)


        info = self.trade(high_price, low_price, close_price, trade_volume, leverage)
        reward = info["Reward"]
        self.current_step += 1
        next_state = self.generate_next_state()
        print(f"Next state shape in step method: {next_state.shape}")

        new_data = {
            "Reward": info["Reward"],
            "Balance": info["Balance"],
            "Position": info["Position"],
            "Margin": info["Margin"],
            "Liquidation Price": info["Liquidation Price"],
            "Position Size": info["Position Size"],
            "Open deal Price": info["Open deal Price"],
            "Status": info["Status"]
        }
        new_row = pd.DataFrame([new_data])
        self.training_data = pd.concat([self.training_data, new_row], ignore_index=True)
        # TODO: Обратите внимание на возможное переполнение памяти при использовании pd.concat для self.training_data. Это может стать проблемой, если данные накапливаются и не очищаются, особенно при долгих запусках. При необходимости можно сохранять промежуточные данные или ограничить размер DataFrame.


        # Return the values
        return next_state, reward, self.done, info

    def render(self, mode='human'):
        pass

    def close(self):
        pass


env = TradingEnv('/Users/olbozh/Ai_database/ABSOLUT(with indicators)_stocks-and-etfs-market-data/ABSOLUT(with indicators)_stocks/aaba.us_norm.csv')
#
# # initial_state = env.reset()
# # df = pd.DataFrame(initial_state)
# # df.to_csv('initial_state.csv', index=True)
# #
# # df_scaled = env.normalization("log_return")
# # df_scaled.to_csv('norm.csv', index=True)
#
# action = 0.2, 0.4
# env.step(action)
# env.step(action)
