from gym import spaces
import numpy as np
import pandas as pd
import csv


class TradingEnv:
    def __init__(self, dataframe_path, balance=1000):
        self.df = pd.read_csv(dataframe_path)
        self.n = 30  # Number of steps for computing standard deviation ("mean_std")
        self.method = "custom"
        self.df_scaled = self.normalization(self.method)  # "log_return", "mean_std" или "custom"
        self.sequence_length = 60  # Определяет длину последовательности наблюдений

        # Логи каждого шага
        self.file_name = f"training_data_{self.n}{self.method}_{self.sequence_length}.csv"

        # Internal state - первичные состояния
        self.current_step = self.sequence_length if self.method == "log_return" else self.sequence_length + self.n
        # self.current_step = self.sequence_length
        self.max_leverage = 10
        self.max_single_margin = 10000  # TODO: сейчас не работает, нужно исправить

        self.initial_balance = balance  # Для просадки баланса в награде
        self.balance = balance  # Расчеты в каждом шаге
        self.no_trade_zone = 0.05  # Пороговая зона неторговли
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

        # Вариант: сначала заменим inf в df_standardized на NaN (чтобы потом fillna их)
        df_standardized[cols_to_normalize] = df_standardized[cols_to_normalize].replace([np.inf, -np.inf], np.nan)

        # Заполним NaN средним по столбцу (в том числе те, которые были inf)
        df_standardized[cols_to_normalize] = df_standardized[cols_to_normalize].apply(
            lambda col: col.fillna(col.mean()))

        # Вычисляем скользящее среднее и стандартное отклонение с полным окном
        rolling_mean = df_standardized[cols_to_normalize].rolling(window=self.n).mean()
        rolling_std = df_standardized[cols_to_normalize].rolling(window=self.n).std()

        # Избежание деления на ноль
        rolling_std.replace(0, 1e-8, inplace=True)

        # Стандартизация данных
        df_standardized[cols_to_normalize] = (df_standardized[cols_to_normalize] - rolling_mean) / rolling_std

        # Явно удаление первых `n - 1` строк
        df_standardized.drop(df_standardized.index[:self.n - 1], inplace=True)

        # Добавить проверку на NaN/inf
        if df_standardized.isna().any().any() or df_standardized.isin([np.inf, -np.inf]).any().any():
            print(f"Affected rows:\n{df_standardized[df_standardized.isna().any(axis=1)]}")
            print(f"Affected rows (inf):\n{df_standardized[df_standardized.isin([np.inf, -np.inf]).any(axis=1)]}")
            raise ValueError("Data contains NaN or infinite values.")

        return df_standardized

    def custom_normalization(self):
        """
        Нормализация выбранных признаков:
          • Group A (неограниченные признаки): 'high', 'low', 'close', 'volume', 'SMA14', 'EMA100', 'upperband', 'middleband', 'lowerband', 'ATR'
             – нормализуем с помощью rolling‑стандартизации (окно self.n, например, 20–30 баров)
          • Group B (ограниченные признаки): 'RSI', 'ADX'
             – нормализуем по правилу: (значение - 50) / 50
        """
        # Задаем списки признаков для каждой группы
        group_A = ['high', 'low', 'close', 'volume', 'SMA14', 'EMA100', 'upperband', 'middleband', 'lowerband', 'ATR']
        group_B = ['RSI', 'ADX']
        selected_columns = group_A + group_B

        # Отбираем только нужные столбцы
        df_selected = self.df[selected_columns].copy()

        # Обработка бесконечностей и NaN для всех выбранных столбцов
        df_selected[selected_columns] = df_selected[selected_columns].replace([np.inf, -np.inf], np.nan)
        df_selected[selected_columns] = df_selected[selected_columns].apply(lambda col: col.fillna(col.mean()))

        # -------------------------------
        # Обработка Group A: rolling‑стандартизация
        # -------------------------------
        # Вычисляем скользящее среднее и стандартное отклонение для group_A
        rolling_mean = df_selected[group_A].rolling(window=self.n).mean()
        rolling_std = df_selected[group_A].rolling(window=self.n).std()
        rolling_std.replace(0, 1e-8, inplace=True)

        # Стандартизуем данные
        standardized_A = (df_selected[group_A] - rolling_mean) / rolling_std

        # Удаляем первые (self.n - 1) строк, где отсутствуют полные данные для rolling window
        standardized_A.drop(standardized_A.index[:self.n - 1], inplace=True)
        standardized_A.reset_index(drop=True, inplace=True)

        # -------------------------------
        # Обработка Group B: фиксированное масштабирование
        # -------------------------------
        df_B = df_selected[group_B].copy()
        # Удаляем первые (self.n - 1) строк, чтобы синхронизировать с group_A
        df_B.drop(df_B.index[:self.n - 1], inplace=True)
        df_B.reset_index(drop=True, inplace=True)

        # Применяем преобразование: (значение - 50) / 50
        df_B['RSI'] = (df_B['RSI'] - 50) / 50
        df_B['ADX'] = (df_B['ADX'] - 50) / 50

        # -------------------------------
        # Объединяем группы
        # -------------------------------
        df_normalized = pd.concat([standardized_A, df_B], axis=1)

        # Дополнительная проверка: выбрасываем ошибку, если остались NaN или Inf
        if df_normalized.isna().any().any() or df_normalized.isin([np.inf, -np.inf]).any().any():
            raise ValueError("Normalized data contains NaN or infinite values.")

        return df_normalized

    def normalization(self, method):
        if method == "custom":
            return self.custom_normalization()
        elif method == "log_return":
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

        if self.balance <= 0:
            self.balance = 0  # Убедитесь, что баланс не становится отрицательным
            self.done = True
            self.status = "Liquidated full"
            return  # Завершите дальнейшую обработку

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
        # if new_open_price <= 0 or (self.open_deal_price is not None and self.open_deal_price <= 0):
        #     raise ValueError("Некорректная цена для усреднения позиции.")

        total_margin = self.margin + new_margin
        # if total_margin == 0:  # Avoid division by zero
        #     return "total_margin = 0"
        return (self.margin * self.open_deal_price + new_margin * new_open_price) / total_margin

    # def calculate_liquidation_price(self, open_new_deal_price, new_leverage):
    #     """Calculate the liquidation price based on the position and leverage."""
    #     if open_new_deal_price <= 0:
    #         raise ValueError("Некорректные значения для расчета ликвидационной цены.")
    #
    #     if self.position == "Long":
    #         self.liquidation_price = (open_new_deal_price * new_leverage) / (new_leverage + 1)
    #     elif self.position == "Short":
    #         # Учитываем ликвидационную цену даже для случая new_leverage в [0, 1]
    #         self.liquidation_price = (open_new_deal_price * new_leverage) / (new_leverage - 1) if new_leverage > 1 else open_new_deal_price * 2
    #     return self.liquidation_price
    def calculate_liquidation_price(self, open_new_deal_price, new_leverage):
        # if new_leverage <= 1:
        #     # Обработайте случай, когда плечо ≤ 1, соответствующим образом
        #     return None  # Или установите значение по умолчанию
        if self.position == "Long":
            self.liquidation_price = open_new_deal_price * (1 - 1 / new_leverage)
        elif self.position == "Short":
            self.liquidation_price = open_new_deal_price * (1 + 1 / new_leverage)
        return self.liquidation_price

    def check_liquidation_isol_margin(self):
        """ Проверка на ликвидацию, и ликвидация изолированной маржи при необходимости """

        if (self.liquidation_price != 0
                and ((self.position == "Long" and self.low_price <= self.liquidation_price)
                     or (self.position == "Short" and self.high_price >= self.liquidation_price))):

            self.balance -= abs(self.margin)

            if self.balance <= 0:
                self.balance = 0  # Убедитесь, что баланс не становится отрицательным
                self.done = True
                self.status = "Liquidated full"
                return  # Завершите дальнейшую обработку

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
            self.done = False  # Эпизод продолжается     # TODO: Тут нужно интегрировать self.bankruptcy_limit = 0.2 * self.balance

    def calculate_drawdown(self, open_new_deal_price):
        ''' Функция вычисляет величину просадки (drawdown) в зависимости от типа позиции (Long или Short).
        Просадка важна для измерения риска, поскольку она показывает максимальные потери относительно цены открытия сделки. '''

        if self.balance <= 0:
            return 0

        if self.position == "Short":
            drawdown = ((self.high_price - open_new_deal_price) * abs(self.margin)) / (
                        self.balance * open_new_deal_price)
        elif self.position == "Long":
            drawdown = ((open_new_deal_price - self.low_price) * abs(self.margin)) / (
                        self.balance * open_new_deal_price)
        else:
            drawdown = 0

        return drawdown

    """Моя награда:"""
    # def reward(self, prev_balance, open_new_deal_price):
    #     if prev_balance < 0:
    #         return -1
    #
    #     # R_t = self.balance - prev_balance
    #
    #     # Процентная относительная награда
    #     R_t = (self.balance - prev_balance) / prev_balance
    #     D_t = self.calculate_drawdown(open_new_deal_price) if self.trade_volume != 0 else 0
    #     I_t = 1 if self.trade_volume == 0 else 0    # Штрафуем, если агент мог торговать, но не сделал этого
    #
    #     # Коэффициенты для компонентов награды
    #     beta = 100
    #     lambda_ = 0.1
    #     theta = 0.1 if self.leverage > 1 else 0
    #     Z = -0.1  # Штраф за бездействие
    #
    #     # reward = beta * R_t - lambda_ * D_t - theta * self.leverage + I_t * Z
    #     reward = beta * R_t - lambda_ * D_t + I_t * Z
    #
    #
    #
    #     # # Логарифмическое масштабирование награды
    #     # reward = np.sign(reward) * np.log1p(abs(reward))
    #
    #     # # Логарифмическое масштабирование ТОЛЬКО для отрицательных значений
    #     # if reward < 0:
    #     #     # Эквивалент "reward = np.sign(reward) * np.log1p(abs(reward))"
    #     #     # Но мы знаем, что reward < 0 → sign(reward) = -1
    #     #     # Поэтому можно написать просто:
    #     #     reward = -np.log1p(abs(reward))
    #
    #     return reward

    """1 вариант награды GPT:"""
    # def reward(self, prev_balance, open_new_deal_price):
    #     if self.balance <= 0:
    #         # Сильный штраф или завершаем эпизод
    #         return -10
    #
    #     raw_return = (self.balance - prev_balance) / (prev_balance + 1e-6)
    #
    #     # Клипуем доходность, чтобы не было «взрывов» награды
    #     raw_return = np.clip(raw_return, -0.05, 0.05)  # ±5% за шаг
    #
    #     # Рассчитываем drawdown
    #     D_t = self.calculate_drawdown(open_new_deal_price) if self.trade_volume != 0 else 0
    #     # Можно тоже клиповать:
    #     D_t = min(D_t, 1.0)  # просадка >100% смысла не имеет
    #
    #     # Коэффициенты
    #     beta = 100  # Усилитель доходности
    #     lambd = 0.1  # Штраф за drawdown
    #     zeta = -0.1  # Штраф, если агент бездействует
    #     penalty_50pct = -2.0  # штраф за баланс < 0.5 * init_balance
    #
    #     # reward за доходность и drawdown
    #     reward = beta * raw_return - lambd * D_t
    #
    #     # Проверим, если баланс упал ниже 50%
    #     if self.balance < 0.5 * self.initial_balance:
    #         reward += penalty_50pct
    #
    #     # Штраф за бездействие
    #     if self.trade_volume == 0:
    #         reward += zeta
    #
    #     # Доп. клип финального результата
    #     reward = np.clip(reward, -5.0, 5.0)
    #
    #     return reward

    """2 вариант награды GPT:"""
    # def reward(self, prev_balance, current_price):
    #     """
    #     Гибридная функция награды с учетом:
    #       - Mark-to-Market (частичный)
    #       - Реализованной прибыли при закрытии позиции
    #       - Штрафа за drawdown
    #       - Штрафа за баланс < 50% initial_balance
    #       - Штрафа за бездействие
    #       - Клипования награды
    #     """
    #
    #     # Если баланс <= 0, возвращаем большой штраф (или досрочно завершаем эпизод)
    #     if self.balance <= 0:
    #         return -10.0
    #
    #     # 1) Реализованная прибыль с предыдущего шага
    #     realized_profit = (self.balance - prev_balance) / (prev_balance + 1e-6)
    #     # Ограничим «взрыв» при резких скачках
    #     realized_profit = np.clip(realized_profit, -0.05, 0.05)
    #
    #     # 2) Mark-to-Market для текущей открытой позиции (частичная обратная связь)
    #     mtm_reward = 0.0
    #     if self.position != "Hold" and self.open_deal_price is not None:
    #         if self.position == "Long":
    #             mtm = (current_price - self.open_deal_price) / self.open_deal_price
    #         elif self.position == "Short":
    #             mtm = (self.open_deal_price - current_price) / self.open_deal_price
    #         else:
    #             mtm = 0.0
    #         # Небольшой коэффициент (например, 0.1), чтобы не было чрезмерного шума
    #         mtm_reward = 0.1 * mtm
    #
    #     # 3) «Бонус» при полном закрытии (позиция == "Hold"),
    #     #    чтобы агент понимал ценность «фиксации прибыли»
    #     closing_bonus = 0.0
    #     if self.position == "Hold":
    #         # Усилить (2.0, 3.0 ...) — подбирайте опытным путём
    #         closing_bonus = 2.0 * realized_profit
    #
    #     # 4) Drawdown — просадка (зависит от реализации calculate_drawdown, например,
    #     #    разница между максимальным балансом после открытия сделки и текущим)
    #     if self.trade_volume != 0:
    #         D_t = self.calculate_drawdown(current_price)
    #     else:
    #         D_t = 0.0
    #
    #     # Ограничим просадку в [0, 1.0] (100%)
    #     D_t = min(D_t, 1.0)
    #
    #     # --- Коэффициенты, которые можно тюнить ---
    #     beta = 100.0  # «Усилитель» реальной доходности
    #     lambd = 0.1  # Штраф за drawdown
    #     zeta = -0.1  # Штраф, если агент не торгует (trade_volume == 0)
    #     penalty_50pct = -2.0  # Доп. штраф за просадку баланса < 50% от начального
    #
    #     # 5) Сборка награды
    #     base_reward = (beta * realized_profit) + mtm_reward + closing_bonus - (lambd * D_t)
    #
    #     # Если баланс упал ниже 50% от начального, штрафуем
    #     if self.balance < 0.5 * self.initial_balance:
    #         base_reward += penalty_50pct
    #
    #     # Штраф за бездействие
    #     if self.trade_volume == 0:
    #         base_reward += zeta
    #
    #     # Клипуем общий результат
    #     reward = np.clip(base_reward, -5.0, 5.0)
    #
    #     return reward

    """Самый простой вариант награды GPT:"""
    def reward(self, prev_balance, open_new_deal_price):
        # Если предыдущий баланс не положительный, возвращаем -1 (или завершаем эпизод)
        if prev_balance <= 0:
            return -1

        # R_t = self.balance - prev_balance
        # reward = R_t

        # Вычисляем относительное изменение баланса
        R_t = (self.balance - prev_balance) / prev_balance

        # I_t = 1 if self.trade_volume == 0 else 0    # Штрафуем, если агент мог торговать, но не сделал этого
        # Z = 0.0001  # Штраф за бездействие
        #
        # reward = R_t - I_t * Z

        # Ограничиваем награду, чтобы избежать экстремальных значений
        reward = np.clip(R_t, -1, 1)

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
        open_new_deal_price = float(
            close_price)  # TODO: наверное тут нужно добавить логику проскальзывания, место фичи проверить
        if (new_trade_volume < 0 and self.position == "Long") or (new_trade_volume > 0 and self.position == "Short"):
            self.close_position(open_new_deal_price)

        # Расчет награды совершенного действия
        reward = self.reward(prev_balance, open_new_deal_price)

        # Заканчиваем эпизод, если в self.check_liquidation_isol_margin() закончился баланс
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

        """ Блок: усреднение, если то же направление, или закрытие старой и открытие новой сделки """

        self.trade_volume = new_trade_volume
        available_balance = self.balance - abs(self.margin)  # Доступный баланс
        new_trade_margin = available_balance * self.trade_volume  # self.trade_volume определяет направление сделки, поступает от агента, имеет дапозон значений от -1 до 1 где отрицательные это шорт, а положительные лонг, а в дапозоне плюс минус 2 процента - не делать новых сделок

        # if abs(new_trade_margin) > self.max_single_margin:
        #     new_trade_margin = self.max_single_margin

        if self.trade_volume < 0:
            if self.position == "Short":  # Усреднение Short:
                self.open_deal_price = self.average_entry_price(new_margin=new_trade_margin,
                                                                new_open_price=open_new_deal_price)
                self.margin += new_trade_margin
                self.position_size = self.margin * self.leverage

                if available_balance <= 0:
                    # Если весь баланс уже используется, ликвидационная цена остаётся прежней
                    self.liquidation_price  # Возвращаем текущее значение, а не пересчитываем
                else:
                    self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, self.leverage)
            else:
                self.position = "Short"  # Открытие новой Short позиции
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

                if available_balance <= 0:
                    # Если весь баланс уже используется, ликвидационная цена остаётся прежней
                    self.liquidation_price  # Возвращаем текущее значение, а не пересчитываем
                else:
                    self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, self.leverage)

                # if self.leverage > 1:
                #     self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, new_leverage)
            else:
                self.position = "Long"  # Открытие новой Long позиции
                self.margin = self.balance * self.trade_volume
                self.position_size = self.margin * new_leverage
                self.open_deal_price = open_new_deal_price
                if new_leverage > 1:
                    self.liquidation_price = self.calculate_liquidation_price(self.open_deal_price, new_leverage)
                self.leverage = new_leverage

        # Запрещаем изменение плеча для существующей позиции
        if self.position != "Hold" and new_leverage != self.leverage:
            new_leverage = self.leverage  # Игнорируем попытку изменить плечо

        # Позволяем установить плечо только при открытии новой позиции
        if self.position == "Hold":
            self.leverage = new_leverage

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
            # Для log_return используем последние sequence_length баров
            start = max(self.current_step - self.sequence_length, 0)
            end = self.current_step
        elif self.method in ["mean_std", "custom"]:
            # Для mean_std и custom (rolling standardization) учитываем дополнительное окно self.n
            start = max(self.current_step - self.sequence_length - self.n, 0)
            end = self.current_step - self.n
        else:
            raise ValueError(f"Unknown normalization method: {self.method}")

        if end > len(self.df_scaled):
            self.done = True
            return

        # next_state = self.df_scaled.drop(columns=["datetime"]).iloc[start:end].values
        # TODO: Убедитесь, что столбец "datetime" действительно удалён и больше не используется. В противном случае, это может вызвать ошибку.

        # Если в DataFrame есть столбец "datetime", удаляем его, иначе оставляем все столбцы
        if "datetime" in self.df_scaled.columns:
            next_state = self.df_scaled.drop(columns=["datetime"]).iloc[start:end].values
        else:
            next_state = self.df_scaled.iloc[start:end].values

        return next_state  # TODO: Перепроверить функцию, есть подозрение, что она подает неправильные данные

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
        trade_volume, leverage = action

        # Масштабирование плеча
        leverage = np.clip(leverage, 0, 1)
        leverage = 1 + round(leverage * (self.max_leverage - 1))

        # Проверка на наличие зоны неторговли
        if abs(trade_volume) <= self.no_trade_zone:
            trade_volume = 0

        # Корректируем step_for_absolut
        step_for_absolut = self.current_step - 2  # Тут -2, потому что .iloc[step_for_absolut] считает не по шагам, а индексам с нуля, по-факту это предыдущий шаг

        high_price = self.df['high'].iloc[step_for_absolut]
        low_price = self.df['low'].iloc[step_for_absolut]
        close_price = self.df['close'].iloc[step_for_absolut]

        info = self.trade(high_price, low_price, close_price, trade_volume, leverage)
        reward = info["Reward"]

        # Добавить проверку
        # print(f"Trade info: {info}")

        self.current_step += 1
        next_state = self.generate_next_state()

        new_data = {
            "Current Step": self.current_step,
            "Reward": info["Reward"],
            "Balance": info["Balance"],
            "Position": info["Position"],
            "Margin": abs(info["Margin"]),  # Для облегчения анализа, в расчетах мажа зависит от направления позиции
            "Liquidation Price": info["Liquidation Price"],
            "Position Size": info["Position Size"],
            "Open deal Price": info["Open deal Price"],
            "Status": info["Status"]
        }

        # Сохраняем данные в CSV
        with open(self.file_name, mode='a', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=new_data.keys())
            if file.tell() == 0:  # Проверяем, пуст ли файл (для записи заголовков)
                writer.writeheader()
            writer.writerow(new_data)

        return next_state, reward, self.done, info

    def render(self, mode='human'):
        pass

    def close(self):
        pass

# env = TradingEnv('/Users/olbozh/Ai_database/ABSOLUT(with indicators)_stocks-and-etfs-market-data/ABSOLUT(with indicators)_stocks/aaba.us_norm.csv')

# # Выводим первые 5 строк нормализованных данных
# print(env.df_scaled.head())
#
# next_state = env.generate_next_state()
# print(f"Next state shape: {next_state.shape}")

# if __name__ == "__main__":
#     # Инициализация среды
#     env = TradingEnv('/Users/olbozh/Ai_database/ABSOLUT(with indicators)_stocks-and-etfs-market-data/ABSOLUT(with indicators)_stocks/aaba.us_norm.csv')
#     state = env.reset()
#
#     # Ввод данных вручную
#     while True:
#         try:
#             print("\nВведите значения для trade_volume и leverage (например: -0.5 0.8):")
#             user_input = input("trade_volume leverage: ").strip().split()
#             if len(user_input) != 2:
#                 print("Ошибка: введите два числа через пробел.")
#                 continue
#
#             # Преобразование пользовательского ввода
#             trade_volume, leverage = map(float, user_input)
#
#             # Выполнение шага среды
#             next_state, reward, done, info = env.step((trade_volume, leverage))
#
#             # # Вывод результатов
#             # print("\n--- Результаты шага ---")
#             # print(f"Next state shape: {next_state.shape if next_state is not None else None}")
#             # print(f"Reward: {reward}")
#             # print(f"Info: {info}")
#             # print(f"Done: {done}")
#
#             # Условие выхода
#             if done:
#                 print("\nЭпизод завершён. Сбрасываю среду...")
#                 state = env.reset()
#
#         except Exception as e:
#             print(f"Произошла ошибка: {e}")