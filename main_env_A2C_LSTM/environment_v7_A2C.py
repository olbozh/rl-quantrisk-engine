from gym import spaces
import numpy as np
import pandas as pd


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
        self.no_trade_zone = 0.02  # Пороговая зона неторговли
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

        self.training_data = []  # Инициализация пустого списка; Это предотвратит возможные ошибки AttributeError и будет более эффективно по памяти.

        # Пространства действий, наблюдений, награды
        self.action_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(self.sequence_length, self.df_scaled.shape[1]),
                                            dtype=np.float32)  # -1 to exclude datetime
        self.reward_range = (-np.inf, np.inf)

        # self.training_data = pd.DataFrame(
        #     columns=["Reward", "Balance", "Position", "Margin", "Liquidation Price", "Position Size", "Open deal Price",
        #              "Status"])

    """ Блок нормализации данных: """

    def normalize_log_return(self):
        # Выбор столбцов для нормализации (все столбцы, кроме 'datetime')
        cols_to_normalize = self.df.columns[1:]
        df_normalized = self.df.copy()

        epsilon = 1e-8  # Малое число для избежания деления на ноль и логарифма нуля

        # Вычисление логарифмической доходности с добавлением epsilon
        df_normalized[cols_to_normalize] = np.log(
            (df_normalized[cols_to_normalize] + epsilon) / (df_normalized[cols_to_normalize].shift(1) + epsilon)
        )

        # Удаление первой строки с NaN после сдвига
        df_normalized.dropna(inplace=True)

        # Замена бесконечных значений на NaN
        df_normalized.replace([np.inf, -np.inf], np.nan, inplace=True)

        # Интерполяция пропущенных значений
        df_normalized.interpolate(method='linear', inplace=True)

        # Заполнение оставшихся NaN нулями (если есть)
        df_normalized.fillna(0, inplace=True)

        return df_normalized

    def rolling_standardize(self):
        # Выбор столбцов для нормализации (все столбцы, кроме 'datetime')
        cols_to_normalize = self.df.columns[1:]
        df_standardized = self.df.copy()

        # Вычисляем скользящее среднее и стандартное отклонение с полным окном
        rolling_mean = df_standardized[cols_to_normalize].rolling(window=self.n).mean()
        rolling_std = df_standardized[cols_to_normalize].rolling(window=self.n).std()

        # Избежание деления на ноль
        rolling_std.replace(0, 1e-8, inplace=True)

        # Стандартизация данных
        df_standardized[cols_to_normalize] = (df_standardized[cols_to_normalize] - rolling_mean) / rolling_std

        # Явное удаление первых `n - 1` строк
        df_standardized.drop(df_standardized.index[:self.n - 1], inplace=True)

        return df_standardized

    def normalization(self, method):
        if method == "log_return":
            return self.normalize_log_return()
        elif method == "mean_std":
            return self.rolling_standardize()
        else:
            raise ValueError(f"Invalid normalization method: {method}")



    """ Блок торговой логики: """

    def close_position(self, close_deal_price):
        """Close the current position and update the balance."""
        if self.open_deal_price is None or close_deal_price <= 0:
            raise ValueError("Некорректная цена для закрытия позиции или отсутствует начальная цена.")

        profit_or_loss = 0
        if self.position == "Long":
            profit_or_loss = self.position_size * (close_deal_price - self.open_deal_price) / self.open_deal_price
        elif self.position == "Short":
            profit_or_loss = self.position_size * (self.open_deal_price - close_deal_price) / self.open_deal_price
        self.balance += profit_or_loss

        # Сброс параметров позиции
        self.margin = 0
        self.position_size = 0
        self.liquidation_price = 0
        self.position = "Hold"
        self.open_deal_price = None
        self.leverage = 1
        self.trade_volume = 0

        self.status = "Closed position"

    def average_entry_price(self, new_margin, new_open_price):
        """	Функция предназначена для вычисления средней цены входа в позицию при добавлении нового объема.
        Это полезно для расчёта, когда агент увеличивает позицию в том же направлении (Long или Short)."""
        if new_open_price <= 0 or (self.open_deal_price is not None and self.open_deal_price <= 0):
            raise ValueError("Некорректная цена для усреднения позиции.")

        total_margin = self.margin + new_margin
        # if total_margin == 0:  # Avoid division by zero
        #     return "total_margin = 0"
        return (self.margin * self.open_deal_price + new_margin * new_open_price) / total_margin

    def calculate_liquidation_price(self, open_new_deal_price, new_leverage):
        """Calculate the liquidation price based on the position and leverage."""
        if open_new_deal_price <= 0:
            raise ValueError("Некорректные значения для расчета ликвидационной цены.")

        if self.position == "Long":
            self.liquidation_price = (open_new_deal_price * new_leverage) / (new_leverage + 1)
        elif self.position == "Short":
            # Учитываем ликвидационную цену даже для случая new_leverage в [0, 1]
            self.liquidation_price = (open_new_deal_price * new_leverage) / (new_leverage - 1) if new_leverage > 1 else open_new_deal_price * 2
        return self.liquidation_price
    # def calculate_liquidation_price(self, open_new_deal_price, new_leverage):
    #     if new_leverage <= 1:
    #         # Обработайте случай, когда плечо ≤ 1, соответствующим образом
    #         return None  # Или установите значение по умолчанию
    #     if self.position == "Long":
    #         self.liquidation_price = open_new_deal_price * (1 - 1 / new_leverage)
    #     elif self.position == "Short":
    #         self.liquidation_price = open_new_deal_price * (1 + 1 / new_leverage)
    #     return self.liquidation_price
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
        ''' Функция вычисляет величину просадки (drawdown) в зависимости от типа позиции (Long или Short).
        Просадка важна для измерения риска, поскольку она показывает максимальные потери относительно цены открытия сделки. '''

        # if open_new_deal_price <= 0 or self.balance <= 0:
        #     raise ValueError("Некорректные значения для расчета просадки. open_new_deal_price <= 0 or self.balance <= 0")

        if self.position == "Short":
            return ((self.high_price - open_new_deal_price) * abs(self.margin)) / (self.balance * open_new_deal_price)
        elif self.position == "Long":
            return ((open_new_deal_price - self.low_price) * abs(self.margin)) / (self.balance * open_new_deal_price)
        return 0

    def reward(self, prev_balance, open_new_deal_price):
        # if prev_balance < 0:
        #     raise ValueError("Некорректное значение предыдущего баланса. prev_balance < 0")

        R_t = self.balance - prev_balance
        D_t = self.calculate_drawdown(open_new_deal_price) if self.trade_volume != 0 else 0
        I_t = 1 if self.trade_volume == 0 else 0    # Штрафуем, если агент мог торговать, но не сделал этого

        # Коэффициенты для компонентов награды
        beta = 0.1
        lambda_ = 0.5
        theta = 0.5 if self.leverage > 1 else 0
        Z = -0.1  # Штраф за бездействие

        reward = beta * R_t - lambda_ * D_t - theta * self.leverage + I_t * Z

        return reward

    def trade(self, high_price, low_price, close_price, new_trade_volume, new_leverage):
        """Блок: расчеты уже открытой в прошлом шаге сделки """
        if new_leverage <= 0:
            raise ValueError("Кредитное плечо должно быть больше нуля.")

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
        new_trade_margin = available_balance * self.trade_volume   # self.trade_volume определяет направление сделки, поступает от агента, имеет дапозон значений от -1 до 1 где отрицательные это шорт, а положительные лонг, а в дапозоне плюс минус 2 процента - не делать новых сделок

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
                self.position = "Short"   # Открытие новой Short позиции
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
                if self.leverage > 1:
                    self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, new_leverage)
            else:
                self.position = "Long"   # Открытие новой Long позиции
                self.margin = self.balance * self.trade_volume
                self.position_size = self.margin * new_leverage
                self.open_deal_price = open_new_deal_price
                if new_leverage > 1:
                    self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, new_leverage)
                self.leverage = new_leverage

        self.status = "Liquidated and opened new" if self.status == "Liquidated" else self.status

        # Логирование состояния после торговли (можно использовать для отладки)
        # print(f"Trade executed: Reward={reward}, Balance={self.balance}, Position={self.position}, "
        #       f"Margin={self.margin}, Liquidation Price={self.liquidation_price}, "
        #       f"Position Size={self.position_size}, Open deal Price={self.open_deal_price}, Status={self.status}")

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
        df_training_data = pd.DataFrame(self.training_data)
        df_training_data.to_csv(filename, index=True)

    def generate_next_state(self):
        # TODO: Проблема: Если generate_next_state возвращает None, когда self.done равен True, агент может столкнуться с ошибками.
        #   Верните последнее корректное состояние или массив нулей с соответствующей формой, когда эпизод завершен.
        # if self.done:
        #     return np.zeros((self.sequence_length, num_features))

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
        # TODO: Убедитесь, что столбец "datetime" действительно удалён и больше не используется. В противном случае, это может вызвать ошибку.

        # print(f"Next state shape in generate_next_state: {next_state.shape}")
        return next_state   # TODO: Перепроверить функцию, есть подозрение, что она подает неправильные данные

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

    # def step(self, action):
    #     # Extract the action values
    #     # trade_volume, leverage, take_profit, stop_loss = action
    #     trade_volume, leverage = action
    #
    #     # Масштабирование плеча, чтобы оно всегда приводило к целому числу в диапазоне от 1 до self.max_leverage.
    #     leverage = (leverage + 1) / 2  # Масштабируем к диапазону [0,1]
    #     leverage = 1 + round(leverage * (self.max_leverage - 1))  # Масштабируем к диапазону [1, max_leverage]
    #
    #     # Проверка на наличие зоны неторговли
    #     if abs(trade_volume) <= self.no_trade_zone:
    #         trade_volume = 0
    #
    #     # TODO: ВОТ ПРОБЛЕМНОЕ МЕСТО
    #     # step_for_absolut = self.current_step if self.method == "log_return" else self.current_step - self.n
    #     step_for_absolut = self.current_step if self.method == "log_return" else self.current_step - 2
    #     # open_price = self.df['open'].iloc[step_for_absolut]
    #     high_price = self.df['high'].iloc[step_for_absolut]
    #     low_price = self.df['low'].iloc[step_for_absolut]
    #     close_price = self.df['close'].iloc[step_for_absolut]
    #
    #     # print(high_price)
    #     # print(low_price)
    #     # print(close_price)
    #
    #     info = self.trade(high_price, low_price, close_price, trade_volume, leverage)
    #     reward = info["Reward"]
    #     self.current_step += 1
    #     next_state = self.generate_next_state()
    #     # print(f"Next state shape in step method: {next_state.shape}")
    #
    #     new_data = {
    #         "Reward": info["Reward"],
    #         "Balance": info["Balance"],
    #         "Position": info["Position"],
    #         "Margin": info["Margin"],
    #         "Liquidation Price": info["Liquidation Price"],
    #         "Position Size": info["Position Size"],
    #         "Open deal Price": info["Open deal Price"],
    #         "Status": info["Status"]
    #     }
    #     new_row = pd.DataFrame([new_data])
    #     self.training_data = pd.concat([self.training_data, new_row], ignore_index=True)
    #
    #     # TODO: Обратите внимание на возможное переполнение памяти при использовании pd.concat для self.training_data. Это может стать проблемой, если данные накапливаются и не очищаются, особенно при долгих запусках. При необходимости можно сохранять промежуточные данные или ограничить размер DataFrame.
    #     # В методе step добавляйте словари в этот список вместо объединения DataFrame’ов:
    #     # self.training_data.append(new_data)  # Добавляем словарь в список
    #     # В конце обучения, при необходимости, преобразуйте self.training_data в DataFrame.
    #
    #
    #     # Return the values
    #     return next_state, reward, self.done, info

    def step(self, action):
        trade_volume, leverage = action

        # Масштабирование плеча
        leverage = np.clip(leverage, 0, 1)
        leverage = 1 + round(leverage * (self.max_leverage - 1))

        # Проверка на наличие зоны неторговли
        if abs(trade_volume) <= self.no_trade_zone:
            trade_volume = 0

        # Корректируем step_for_absolut
        step_for_absolut = self.current_step - 2  # Исправлено здесь

        high_price = self.df['high'].iloc[step_for_absolut]
        low_price = self.df['low'].iloc[step_for_absolut]
        close_price = self.df['close'].iloc[step_for_absolut]

        info = self.trade(high_price, low_price, close_price, trade_volume, leverage)
        reward = info["Reward"]
        self.current_step += 1
        next_state = self.generate_next_state()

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
        self.training_data.append(new_data)  # Добавляем словарь в список

        return next_state, reward, self.done, info

    def render(self, mode='human'):
        pass

    def close(self):
        pass


# env = TradingEnv('/Users/olbozh/Ai_database/ABSOLUT(with indicators)_stocks-and-etfs-market-data/ABSOLUT(with indicators)_stocks/aaba.us_norm.csv')
#
# # Выводим первые 5 строк нормализованных данных
# print(env.df_scaled.head())

