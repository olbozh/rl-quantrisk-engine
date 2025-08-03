import numpy as np
import pandas as pd
import csv


class TradingEnv:
    def __init__(self, dataframe_path, balance=1000):
        """
        Упрощённая торговая среда: Buy (Long), Sell (закрытие Long), Hold.
        Действия:
          - 0: Ничего не делать
          - 1: Купить (Long), если сейчас Hold
          - 2: Продать (закрыть Long), если сейчас Long
        """

        self.df = pd.read_csv(dataframe_path)
        self.n = 30  # Кол-во шагов для rolling-стандартизации
        self.method = "absolut"   # Можно менять на "log_return", "mean_std", "custom" или "absolut"
        self.df_scaled = self.normalization(self.method)

        self.sequence_length = 1
        self.file_name = f"training_data_{self.n}{self.method}_{self.sequence_length}.csv"

        # При использовании log_return нужно начинать с self.sequence_length
        # При mean_std и custom сдвигаем на self.n
        self.current_step = (
            self.sequence_length if self.method in ["log_return", "absolut"] else self.sequence_length + self.n
        )

        # === Начальные параметры баланса и позиции ===
        self.initial_balance = balance
        self.balance = balance
        self.prev_equity = balance  # В начале равна начальному балансу

        # Параметры позиции
        self.position = "Hold"
        self.open_price = None

        # Поля, которые больше не играют роль (для совместимости с исходной структурой):
        self.margin = 0
        self.position_size = 0
        self.liquidation_price = 0
        self.trade_volume = 0
        self.leverage = 1
        self.status = "Safe"

        self.done = False
        self.training_data = []  # Для лога

    """ ========= ЛОГИКА НОРМАЛИЗАЦИИ (БЕЗ ИЗМЕНЕНИЙ) ========= """

    def normalize_log_return(self):
        # Выбор столбцов для нормализации (все столбцы, кроме 'datetime')
        cols_to_normalize = self.df.columns[1:]
        df_normalized = self.df.copy()

        epsilon = 1e-8

        df_normalized[cols_to_normalize] = np.log(
            (df_normalized[cols_to_normalize] + epsilon)
            / (df_normalized[cols_to_normalize].shift(1) + epsilon)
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

        df_standardized[cols_to_normalize] = (
            df_standardized[cols_to_normalize] - rolling_mean
        ) / rolling_std

        df_standardized.drop(df_standardized.index[:self.n - 1], inplace=True)

        if df_standardized.isna().any().any() or df_standardized.isin([np.inf, -np.inf]).any().any():
            raise ValueError("Data contains NaN or infinite values after rolling_standardize.")

        return df_standardized

    def custom_normalization(self):
        group_A = ['high', 'low', 'close', 'volume', 'SMA14', 'EMA100',
                   'upperband', 'middleband', 'lowerband', 'ATR']
        group_B = ['RSI', 'ADX']
        selected_columns = group_A + group_B

        df_selected = self.df[selected_columns].copy()
        df_selected[selected_columns] = df_selected[selected_columns].replace([np.inf, -np.inf], np.nan)
        df_selected[selected_columns] = df_selected[selected_columns].apply(lambda col: col.fillna(col.mean()))

        rolling_mean = df_selected[group_A].rolling(window=self.n).mean()
        rolling_std = df_selected[group_A].rolling(window=self.n).std()
        rolling_std.replace(0, 1e-8, inplace=True)
        standardized_A = (df_selected[group_A] - rolling_mean) / rolling_std

        standardized_A.drop(standardized_A.index[:self.n - 1], inplace=True)
        standardized_A.reset_index(drop=True, inplace=True)

        df_B = df_selected[group_B].copy()
        df_B.drop(df_B.index[:self.n - 1], inplace=True)
        df_B.reset_index(drop=True, inplace=True)
        df_B['RSI'] = (df_B['RSI'] - 50) / 50
        df_B['ADX'] = (df_B['ADX'] - 50) / 50

        df_normalized = pd.concat([standardized_A, df_B], axis=1)

        if df_normalized.isna().any().any() or df_normalized.isin([np.inf, -np.inf]).any().any():
            raise ValueError("Normalized data contains NaN or infinite values.")

        return df_normalized

    def absolut_normalization(self):
        # Возвращаем копию исходного DataFrame без каких-либо преобразований.
        return self.df.copy()

    def normalization(self, method):
        if method == "custom":
            return self.custom_normalization()
        elif method == "log_return":
            return self.normalize_log_return()
        elif method == "mean_std":
            return self.rolling_standardize()
        elif method == "absolut":
            return self.absolut_normalization()
        else:
            raise ValueError(f"Invalid normalization method: {method}")

    """ ============ УПРОЩЁННАЯ ТОРГОВАЯ ЛОГИКА ============ """

    def close_position(self, close_price):
        """
        Закрытие текущей позиции (если Long).
        При закрытии вычисляем PnL и корректируем баланс.
        """
        if self.open_price is None:
            return  # Не было открытой позиции — ничего не делаем

        # Реализованная прибыль/убыток
        profit = (close_price - self.open_price)
        self.balance += profit

        # Если баланс ушёл ≤ 0 — эпизод завершаем
        if self.balance <= 0:
            self.balance = 0
            self.done = True
            self.status = "Bankrupt"
        else:
            self.status = "Closed position"

        # Сброс
        self.position = "Hold"
        self.open_price = None

    def reward(self, prev_balance, close_price):
        """
        Простейшая награда: Δ баланса относительно прошлого шага, в долях, с клипом.
        """
        if prev_balance <= 0:
            return -1

        # R_t = (self.balance - prev_balance) / (prev_balance + 1e-6)
        # reward = np.clip(R_t, -1, 1)
        # return reward

        new_float_pnl = 0.0
        if self.position == "Long" and self.open_price is not None:
            new_float_pnl = (close_price - self.open_price)
        equity_after = self.balance + new_float_pnl

        # 4) Формируем reward
        delta_equity = equity_after - self.prev_equity
        delta_percent = delta_equity / (abs(self.prev_equity) + 1e-8)
        reward = np.clip(delta_percent, -1.0, 1.0)
        return reward

    def trade(self, close_price, action):
        # """
        # Обработка действия агента (0=Hold, 1=Buy/Long, 2=Sell).
        # - Если уже в позиции (Long) и агент «продал», закрываем позицию.
        # - Если Hold и агент «купил», открываем позицию.
        # """
        # prev_balance = self.balance
        # reward = self.reward(prev_balance, close_price)
        #
        # # 1) Если была открыта Long‑позиция и пришло действие Sell (2):
        # if self.position == "Long" and action == 2:
        #     self.close_position(close_price)
        #
        # # 2) Если мы в Hold и пришло действие Buy (1):
        # elif self.position == "Hold" and action == 1:
        #     self.position = "Long"
        #     self.open_price = close_price
        #     self.status = "Opened Long"
        # # В остальных случаях — либо делаем Hold, либо действие не подходит (например, Sell при Hold)
        # # Тогда ничего не меняем, self.position остаётся прежней
        #
        # # 3) Обновляем prev_equity, чтобы на следующем шаге уже считалось от нового значения
        # new_float_pnl = 0.0
        # if self.position == "Long" and self.open_price is not None:
        #     new_float_pnl = (close_price - self.open_price)
        # equity_after = self.balance + new_float_pnl
        # self.prev_equity = equity_after

        # 1) Запоминаем equity до применения действия
        old_equity = self.balance
        if self.position == "Long" and self.open_price is not None:
            old_equity += (close_price - self.open_price)

        # 2) Применяем действие
        if self.position == "Long" and action == 2:
            self.close_position(close_price)  # тут изменяется self.balance
        elif self.position == "Hold" and action == 1:
            self.position = "Long"
            self.open_price = close_price
            self.status = "Opened Long"

        # 3) Считаем новый equity (уже после того, как позиция закрылась или открылась)
        new_equity = self.balance
        if self.position == "Long" and self.open_price is not None:
            new_equity += (close_price - self.open_price)

        # 4) reward = разница между тем, что стало и что было
        delta_equity = new_equity - self.prev_equity
        delta_percent = delta_equity / (abs(self.prev_equity) + 1e-8)
        reward = np.clip(delta_percent, -1.0, 1.0)

        # 5) Обновляем prev_equity
        self.prev_equity = new_equity

        info = {
            "Reward": reward,
            "Balance": self.balance,
            "Position": self.position,
            "Margin": self.margin,
            "Liquidation Price": self.liquidation_price,
            "Position Size": self.position_size,
            "Open deal Price": self.open_price if self.open_price else 0.0,
            "Status": self.status
        }
        return info

    """ ============ БЛОК СРЕДЫ (RESET, STEP, RENDER, ETC.) ============ """

    def save_training_data(self, filename):
        df_training_data = pd.DataFrame(self.training_data)
        df_training_data.to_csv(filename, index=True)

    def generate_next_state(self):
        """
        Возвращает окно данных [sequence_length] (или меньше — если дошли до конца).
        Если step вышел за пределы, помечаем done и возвращаем None.
        """
        if self.method in ["log_return", "absolut"]:
            start = max(self.current_step - self.sequence_length, 0)
            end = self.current_step
        elif self.method in ["mean_std", "custom"]:
            start = max(self.current_step - self.sequence_length - self.n, 0)
            end = self.current_step - self.n
        else:
            raise ValueError(f"Unknown normalization method: {self.method}")

        if end > len(self.df_scaled):
            self.done = True
            return None

        # Если в DataFrame есть столбец "datetime", убираем его
        if "datetime" in self.df_scaled.columns:
            features = self.df_scaled.drop(columns=["datetime"]).iloc[start:end].values
        else:
            features = self.df_scaled.iloc[start:end].values

        # Добавим признак позиции:
        pos_flag = 1.0 if self.position == "Long" else 0.0

        # Так как sequence_length=1, features обычно shape=(1, num_features).
        # Добавим еще один столбец, чтобы стало shape=(1, num_features+1).
        pos_flag_col = np.array([[pos_flag]], dtype=np.float32)

        # Склеим по горизонтали
        next_state = np.hstack([features, pos_flag_col])

        # Если у вас sequence_length>1, делаем:
        # pos_col = np.full((features.shape[0], 1), pos_flag, dtype=np.float32)
        # next_state = np.hstack([features, pos_col])
        return next_state

    def reset(self, balance=1000):
        """
        Сброс среды к начальному состоянию.
        """
        self.current_step = (
            self.sequence_length if self.method in ["log_return", "absolut"] else self.sequence_length + self.n
        )
        self.done = False

        self.balance = balance
        self.prev_equity = balance
        self.position = "Hold"
        self.open_price = None
        self.margin = 0
        self.position_size = 0
        self.liquidation_price = 0
        self.leverage = 1
        self.status = "Safe"

        # Очищаем / перезапускаем лог
        self.training_data = []

        initial_state = self.generate_next_state()
        return initial_state

    def step(self, action):
        """
        Делаем шаг.
        action: int (0=Hold, 1=Buy, 2=Sell).
        Вызываем trade(), получаем reward, формируем info.
        Увеличиваем self.current_step, генерируем next_state.
        """
        if self.method in ["log_return", "absolut"]:
            step_for_absolut = self.current_step - 2
        else:
            step_for_absolut = self.current_step - 2  # Тут -2, потому что .iloc[step_for_absolut] считает не по шагам, а индексам с нуля, по-факту это предыдущий шаг

        if step_for_absolut >= len(self.df):
            self.done = True
            return None, 0.0, True, {}

        close_price = float(self.df['close'].iloc[step_for_absolut])

        # Обработка действия
        info = self.trade(close_price, action)
        reward = info["Reward"]  # взяли reward из результата trade()

        self.current_step += 1
        next_state = self.generate_next_state()

        # Логируем
        new_data = {
            "Current Step": self.current_step,
            "Reward": reward,
            "Balance": self.balance,
            "Position": self.position,
            "Margin": abs(self.margin),
            "Liquidation Price": self.liquidation_price,
            "Position Size": self.position_size,
            "Open deal Price": self.open_price if self.open_price else 0.0,
            "Status": self.status
        }

        # Сохраняем в CSV (при желании).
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


# Предполагается, что класс TradingEnv уже импортирован или объявлен в этом скрипте.
# Если нет, вставьте сюда код класса TradingEnv.

# Путь к одному из сгенерированных CSV-файлов (убедитесь, что такой файл существует)
DUMMY_FILE_PATH = "/Users/olbozh/PycharmProjects/AI_data/main_env_GPT_PPO_LSTM/dummy_data_folder/dummy_sorted_1.csv"


# ========= ТЕСТЫ НОРМАЛИЗАЦИИ =========

def test_absolut_normalization():
    """
    Проверяем, что при использовании 'absolut' нормализации данные,
    подаваемые агенту, совпадают с исходными.
    """
    # Читаем оригинальный DataFrame из существующего CSV
    df_original = pd.read_csv(DUMMY_FILE_PATH)

    # Инициализируем среду с выбранным файлом
    env = TradingEnv(DUMMY_FILE_PATH, balance=1000)
    env.method = "absolut"
    env.df_scaled = env.normalization("absolut")

    # При 'absolut' нормализации среда просто возвращает копию исходных данных
    pd.testing.assert_frame_equal(env.df_scaled.reset_index(drop=True),
                                  df_original.reset_index(drop=True))
    print("Absolut normalization test passed.")


def test_mean_std_normalization():
    """
    Проверяем корректность rolling‑стандартизации (mean_std):
      - Первые (n-1) строк отбрасываются.
      - Первая строка нормализованных данных соответствует строке с индексом n-1 в исходном DataFrame.
      - Для каждой колонки (кроме 'datetime') рассчитываем вручную стандартизированное значение.
    """
    df_original = pd.read_csv(DUMMY_FILE_PATH)

    # Инициализируем среду и выбираем режим 'mean_std'
    env = TradingEnv(DUMMY_FILE_PATH, balance=1000)
    env.method = "mean_std"
    env.n = 30  # окно в 30 шагов
    env.df_scaled = env.normalization("mean_std")

    # Первая строка нормализованных данных соответствует строке с индексом n-1 исходного DataFrame
    original_index = env.n - 1  # 29
    cols_to_test = df_original.columns[1:]  # исключаем 'datetime'

    for col in cols_to_test:
        # Рассчитываем rolling mean и std для окна: [original_index - (n-1) ... original_index]
        window = df_original[col].iloc[original_index - (env.n - 1): original_index + 1]
        rolling_mean = window.mean()
        rolling_std = window.std()
        if rolling_std == 0:
            rolling_std = 1e-8
        expected_val = (df_original[col].iloc[original_index] - rolling_mean) / rolling_std

        normalized_val = env.df_scaled[col].iloc[0]
        assert np.isclose(expected_val, normalized_val, atol=1e-5), (
            f"Mismatch in {col}: expected {expected_val}, got {normalized_val}"
        )
    print("Mean_std normalization test passed.")


# ========= ТЕСТЫ ТОРГОВОЙ ЛОГИКИ =========

def test_trade_logic():
    """
    Проверяем торговую логику:
      1. После reset() (для mean_std: current_step = sequence_length + n) текущий шаг корректно установлен.
      2. При действии Buy (action=1) позиция открывается (position становится 'Long') и цена открытия соответствует значению 'close'
         из исходного DataFrame по индексу current_step - 2.
      3. При действии Sell (action=2) позиция закрывается, баланс пересчитывается с учётом разницы между ценой продажи и ценой открытия.
      4. Проверяется, возвращается ли значение reward (если reward==None – выводится предупреждение).
    """
    df_original = pd.read_csv(DUMMY_FILE_PATH)

    # Инициализируем среду, используем режим "mean_std"
    env = TradingEnv(DUMMY_FILE_PATH, balance=1000)
    env.method = "mean_std"
    env.n = 30
    env.sequence_length = 1
    env.df_scaled = env.normalization("mean_std")

    # Reset среды: для mean_std current_step = sequence_length + n, т.е. 1+30 = 31
    state = env.reset(1000)
    initial_step = env.current_step  # должно быть 31

    # --- Тест действия Buy (action=1) ---
    # Согласно логике метода step(), индекс для close price вычисляется как:
    # step_for_absolut = current_step - 2. При current_step=31 это дает индекс 29.
    expected_buy_price = float(env.df['close'].iloc[29])

    next_state, reward, done, info = env.step(1)

    # Проверяем, что после действия Buy позиция становится 'Long'
    assert env.position == "Long", f"After Buy action, expected position 'Long', got {env.position}"
    assert np.isclose(env.open_price, expected_buy_price), (
        f"Expected open price {expected_buy_price}, got {env.open_price}"
    )
    assert info.get("Status") == "Opened Long", f"Expected status 'Opened Long', got {info.get('Status')}"

    if reward is None:
        print("Warning: Reward function did not return a value on Buy action. Check the reward() implementation.")
    else:
        print("Buy action reward:", reward)

    # --- Тест действия Sell (action=2) ---
    prev_balance = env.balance
    # При Sell позиция закрывается. При вызове step() используется:
    # step_for_absolut = current_step - 2. Для текущего current_step это даст соответствующий индекс.
    next_state, reward, done, info = env.step(2)

    # После Sell позиция должна сброситься (Hold)
    assert env.position == "Hold", f"After Sell action, expected position 'Hold', got {env.position}"

    # Рассчитаем ожидаемый баланс
    sell_index = env.current_step - 3
    sell_price = float(env.df['close'].iloc[sell_index])
    profit = sell_price - expected_buy_price
    expected_balance = prev_balance + profit

    assert np.isclose(env.balance, expected_balance, atol=1e-5), (
        f"Expected balance {expected_balance}, got {env.balance}"
    )
    assert info.get("Status") == "Closed position", f"Expected status 'Closed position', got {info.get('Status')}"

    print("Trade logic test passed.")


# ========= ФУНКЦИЯ ЗАПУСКА ВСЕХ ТЕСТОВ =========

def run_all_tests():
    try:
        print("Running Absolut Normalization Test...")
        test_absolut_normalization()
        print("\nRunning Mean_std Normalization Test...")
        test_mean_std_normalization()
        print("\nRunning Trade Logic Test...")
        test_trade_logic()
        print("\nAll tests passed successfully.")
    except AssertionError as e:
        print("\nTest failed:", e)
    except Exception as ex:
        print("\nAn unexpected error occurred:", ex)


if __name__ == '__main__':
    run_all_tests()