from gym import spaces
import numpy as np
import pandas as pd
import csv


class TradingEnv:
    def __init__(self, dataframe_path, balance=1000):
        self.df = pd.read_csv(dataframe_path)
        self.n = 10  # число шагов для расчёта скользящего стандартного отклонения (метод "mean_std")
        self.method = "mean_std"
        self.df_scaled = self.normalization(self.method)  # "log_return" или "mean_std"
        self.sequence_length = 60  # длина последовательности наблюдений

        # Файл для логирования шагов
        self.file_name = f"training_data_{self.n}{self.method}_{self.sequence_length}.csv"

        # Инициализация внутреннего состояния
        self.current_step = self.sequence_length if self.method == "log_return" else self.sequence_length + self.n
        self.max_leverage = 10
        self.max_single_margin = 10000  # TODO: сейчас не работает, нужно исправить

        self.initial_balance = balance
        self.balance = balance
        self.no_trade_zone = 0.1  # порог «зоны бездействия»
        self.MAX_MARGIN = 1   # Максимальная маржа от свободного баланса, которую агент может взять за одно торговое решение

        # Торгуем только лонг – возможные состояния: "Hold" и "Long"
        self.position = "Hold"
        self.margin = 0
        self.position_size = 0
        self.liquidation_price = 0
        self.trade_volume = 0
        self.leverage = 1  # начальное плечо
        self.status = "Safe"
        self.done = False
        self.open_deal_price = None
        self.high_price = None
        self.low_price = None

        self.training_data = []  # для логирования

    """ Нормализация данных (без изменений) """

    def normalize_log_return(self):
        cols_to_normalize = self.df.columns[1:]
        df_normalized = self.df.copy()
        epsilon = 1e-8
        df_normalized[cols_to_normalize] = np.log(
            (df_normalized[cols_to_normalize] + epsilon) / (df_normalized[cols_to_normalize].shift(1) + epsilon)
        )
        df_normalized.dropna(inplace=True)
        df_normalized.replace([np.inf, -np.inf], np.nan, inplace=True)
        df_normalized.interpolate(method='linear', inplace=True)
        df_normalized.fillna(0, inplace=True)
        return df_normalized

    def rolling_standardize(self):
        cols_to_normalize = self.df.columns[1:]
        df_standardized = self.df.copy()
        df_standardized[cols_to_normalize] = df_standardized[cols_to_normalize].replace([np.inf, -np.inf], np.nan)
        df_standardized[cols_to_normalize] = df_standardized[cols_to_normalize].apply(
            lambda col: col.fillna(col.mean()))
        rolling_mean = df_standardized[cols_to_normalize].rolling(window=self.n).mean()
        rolling_std = df_standardized[cols_to_normalize].rolling(window=self.n).std()
        rolling_std.replace(0, 1e-8, inplace=True)
        df_standardized[cols_to_normalize] = (df_standardized[cols_to_normalize] - rolling_mean) / rolling_std
        df_standardized.drop(df_standardized.index[:self.n - 1], inplace=True)
        if df_standardized.isna().any().any() or df_standardized.isin([np.inf, -np.inf]).any().any():
            print(f"Affected rows:\n{df_standardized[df_standardized.isna().any(axis=1)]}")
            print(f"Affected rows (inf):\n{df_standardized[df_standardized.isin([np.inf, -np.inf]).any(axis=1)]}")
            raise ValueError("Data contains NaN or infinite values.")
        return df_standardized

    def normalization(self, method):
        if method == "log_return":
            return self.normalize_log_return()
        elif method == "mean_std":
            return self.rolling_standardize()
        else:
            raise ValueError(f"Invalid normalization method: {method}")

    """ Торговая логика (только лонг) """

    def close_position(self, close_deal_price):
        """Закрываем открытую позицию (лонг) и обновляем баланс."""
        if self.open_deal_price is None or close_deal_price <= 0:
            raise ValueError("Некорректная цена для закрытия позиции или отсутствует начальная цена.")
        # Для лонга: прибыль = позиционный размер * (close_price - open_price) / open_price
        if self.position == "Long":
            profit_or_loss = self.position_size * (close_deal_price - self.open_deal_price) / self.open_deal_price
        else:
            profit_or_loss = 0
        self.balance += profit_or_loss
        if self.balance <= 0:
            self.balance = 0
            self.done = True
            self.status = "Liquidated full"
            return
        # Сброс параметров
        self.margin = 0
        self.position_size = 0
        self.liquidation_price = 0
        self.position = "Hold"
        self.open_deal_price = None
        self.leverage = 1
        self.trade_volume = 0
        self.status = "Closed position"

    def average_entry_price(self, new_margin, new_open_price):
        total_margin = self.margin + new_margin
        return (self.margin * self.open_deal_price + new_margin * new_open_price) / total_margin

    def calculate_liquidation_price(self, open_new_deal_price, new_leverage):
        if self.position == "Long":
            self.liquidation_price = open_new_deal_price * (1 - 1 / new_leverage)
        return self.liquidation_price

    def check_liquidation_isol_margin(self):
        """Проверка ликвидации для лонговой позиции."""
        if (self.liquidation_price != 0 and
                (self.position == "Long" and self.low_price <= self.liquidation_price)):
            self.balance -= abs(self.margin)
            if self.balance <= 0:
                self.balance = 0
                self.done = True
                self.status = "Liquidated full"
                return
            self.margin = 0
            self.position_size = 0
            self.liquidation_price = 0
            self.position = "Hold"
            self.open_deal_price = None
            self.leverage = 1
            self.trade_volume = 0
            self.status = "Liquidated and opened new"
        else:
            self.status = "Safe"
            self.done = False

    def calculate_drawdown(self, open_new_deal_price):
        if self.balance <= 0:
            return 0
        if self.position == "Long":
            drawdown = ((open_new_deal_price - self.low_price) * abs(self.margin)) / (
                        self.balance * open_new_deal_price)
        else:
            drawdown = 0
        return drawdown

    def reward(self, prev_balance, current_price):
        if self.balance <= 0:
            return -10.0
        realized_profit = (self.balance - prev_balance) / (prev_balance + 1e-6)
        realized_profit = np.clip(realized_profit, -0.05, 0.05)
        mtm_reward = 0.0
        if self.position != "Hold" and self.open_deal_price is not None:
            mtm = (current_price - self.open_deal_price) / self.open_deal_price
            mtm_reward = 0.1 * mtm
        closing_bonus = 0.0
        if self.position == "Hold":
            closing_bonus = 2.0 * realized_profit
        if self.trade_volume != 0:
            D_t = self.calculate_drawdown(current_price)
        else:
            D_t = 0.0
        D_t = min(D_t, 1.0)
        beta = 100.0
        lambd = 0.1
        zeta = -0.1
        penalty_50pct = -2.0
        base_reward = (beta * realized_profit) + mtm_reward + closing_bonus - (lambd * D_t)
        if self.balance < 0.5 * self.initial_balance:
            base_reward += penalty_50pct
        if self.trade_volume == 0:
            base_reward += zeta
        reward = np.clip(base_reward, -5.0, 5.0)
        return reward

    """
    Функция trade теперь интерпретирует action так:
      - Если trade_volume > no_trade_zone: открыть позицию (если её нет) или добавить к позиции.
      - Если trade_volume < -no_trade_zone: закрыть позицию (если позиция открыта).
      - Если trade_volume в интервале [-no_trade_zone, no_trade_zone]: не совершать никаких действий (hold).

    Кроме того, если позиция уже открыта, попытка изменить leverage игнорируется.
    """

    def trade(self, high_price, low_price, close_price, new_trade_volume, new_leverage):
        if new_leverage <= 0:
            raise ValueError("Кредитное плечо должно быть больше нуля.")
        prev_balance = self.balance
        self.high_price = float(high_price)
        self.low_price = float(low_price)
        open_new_deal_price = float(close_price)
        self.check_liquidation_isol_margin()

        # Определяем поведение в зависимости от величины trade_volume:
        if new_trade_volume > self.no_trade_zone:
            # Сигнал на покупку или добавление к лонговой позиции.
            # Если позиция отсутствует, открываем новую.
            if self.position == "Hold":
                self.position = "Long"
                # Здесь используем всю доступную сумму для открытия позиции
                new_trade_margin = self.balance * self.MAX_MARGIN * new_trade_volume
                self.margin = new_trade_margin
                self.position_size = self.margin * new_leverage
                self.open_deal_price = open_new_deal_price
                if new_leverage > 1:
                    self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, new_leverage)
                self.leverage = new_leverage
            else:
                # Если позиция уже открыта, добавляем к ней.
                # В этом случае игнорируем новое значение leverage (то есть сохраняем прежнее).
                new_trade_margin = (self.balance - abs(self.margin)) * self.MAX_MARGIN * new_trade_volume
                if self.balance - abs(self.margin) > 0:
                    self.open_deal_price = self.average_entry_price(new_margin=new_trade_margin,
                                                                    new_open_price=open_new_deal_price)
                    self.margin += new_trade_margin
                    self.position_size = self.margin * self.leverage
                    self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, self.leverage)
        elif new_trade_volume < -self.no_trade_zone:
            # Сигнал на закрытие позиции.
            if self.position == "Long":
                self.close_position(open_new_deal_price)
        else:
            # Если значение находится в зоне бездействия, то ничего не делаем (hold).
            pass

        # Если позиция уже открыта, изменение leverage запрещено.
        if self.position != "Hold":
            new_leverage = self.leverage

        reward = self.reward(prev_balance, open_new_deal_price)

        if self.done:
            return {
                "Reward": reward,
                "Balance": self.balance,
                "Position": 0,
                "Margin": 0,
                "Liquidation Price": 0,
                "Position Size": 0,
                "Open deal Price": 0,
                "Status": self.status
            }

        # Логирование данных
        new_data = {
            "Current Step": self.current_step,
            "Reward": reward,
            "Balance": self.balance,
            "Position": self.position,
            "Margin": abs(self.margin),
            "Liquidation Price": self.liquidation_price,
            "Position Size": self.position_size,
            "Open deal Price": self.open_deal_price,
            "Status": self.status
        }
        with open(self.file_name, mode='a', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=new_data.keys())
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(new_data)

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

    def save_training_data(self, filename):
        df_training_data = pd.DataFrame(self.training_data)
        df_training_data.to_csv(filename, index=True)

    def generate_next_state(self):
        if self.method == "log_return":
            start = max(self.current_step - self.sequence_length, 0)
            end = self.current_step
        else:
            start = max(self.current_step - self.sequence_length - self.n, 0)
            end = self.current_step - self.n
        if end > len(self.df_scaled):
            self.done = True
            return
        next_state = self.df_scaled.drop(columns=["datetime"]).iloc[start:end].values
        return next_state

    def reset(self, balance=1000):
        self.current_step = self.sequence_length if self.method == "log_return" else self.sequence_length + self.n
        self.done = False
        self.balance = balance
        self.position = "Hold"
        self.margin = 0
        self.position_size = 0
        self.liquidation_price = 0
        self.leverage = 1
        self.status = "Safe"
        self.trade_volume = 0
        self.open_deal_price = None
        self.high_price = None
        self.low_price = None
        initial_state = self.generate_next_state()
        return initial_state

    def step(self, action):
        trade_volume, leverage = action
        leverage = np.clip(leverage, 0, 1)
        leverage = 1 + round(leverage * (self.max_leverage - 1))
        # Ограничение: если значение trade_volume попадает в зону бездействия, оставляем его без изменений
        if abs(trade_volume) <= self.no_trade_zone:
            trade_volume = 0
        step_for_absolut = self.current_step - 2
        high_price = self.df['high'].iloc[step_for_absolut]
        low_price = self.df['low'].iloc[step_for_absolut]
        close_price = self.df['close'].iloc[step_for_absolut]
        info = self.trade(high_price, low_price, close_price, trade_volume, leverage)
        reward = info["Reward"]
        self.current_step += 1
        next_state = self.generate_next_state()
        new_data = {
            "Current Step": self.current_step,
            "Reward": info["Reward"],
            "Balance": info["Balance"],
            "Position": info["Position"],
            "Margin": abs(info["Margin"]),
            "Liquidation Price": info["Liquidation Price"],
            "Position Size": info["Position Size"],
            "Open deal Price": info["Open deal Price"],
            "Status": info["Status"]
        }
        with open(self.file_name, mode='a', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=new_data.keys())
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(new_data)
        return next_state, reward, self.done, info

    def render(self, mode='human'):
        pass

    def close(self):
        pass
