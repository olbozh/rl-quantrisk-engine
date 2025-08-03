import numpy as np
import pandas as pd
import csv
import os


class TradingEnv:
    """
    Упрощённая торговая среда:
      - Действия (discrete): 0=Hold, 1=Buy (открыть Long), 2=Sell (закрыть Long).
      - Одна сделка (позиция) в момент времени, без плеча, без комиссий.
      - Награда: (equity_after - equity_before), либо в долях, по выбору.
      - Нормализация данных: "none", "standard", "minmax", "log_return".
      - Можно настроить sequence_length>1, чтобы отдавать "окно" последних N строк.
    """

    def __init__(
            self,
            csv_file_path: str,
            balance: float = 1000.0,
            sequence_length: int = 1,
            normalization: str = "none",  # "none", "standard", "minmax", "log_return"
            clip_reward: bool = True,
            reward_scale: float = 1.0
    ):
        """
        Параметры:
        -----------
        csv_file_path : путь к CSV с историческими данными. Минимум должен быть столбец 'close'.
        balance       : начальный баланс (фиат).
        sequence_length : длина окна, возвращаемого в state. Если 1, то отдаём только текущую строку.
        normalization : метод нормализации. "none", "standard", "minmax", "log_return".
        clip_reward   : если True, то reward будет ограничиваться [-1, 1].
        reward_scale  : масштабирование награды (можно >1, чтобы усилить сигналы).
        """
        if not os.path.isfile(csv_file_path):
            raise FileNotFoundError(f"Файл {csv_file_path} не найден.")

        self.csv_file_path = csv_file_path
        self.df = pd.read_csv(csv_file_path)
        if 'close' not in self.df.columns:
            raise ValueError("В CSV-файле должен быть столбец 'close'.")

        # Удалим строки с NaN, переиндексируем
        self.df.dropna(inplace=True)
        self.df.reset_index(drop=True, inplace=True)

        # Параметры
        self.initial_balance = balance
        self.balance = balance
        self.position = "flat"  # "flat" или "long"
        self.open_price = None
        self.done = False
        self.sequence_length = sequence_length
        self.normalization = normalization
        self.clip_reward = clip_reward
        self.reward_scale = reward_scale

        # Память для "предыдущей" оценки капитала (equity)
        self.prev_equity = self.balance

        # Подготовим нормализованные данные
        self.df_scaled = self._prepare_data()

        # Текущий индекс бара
        self.current_step = 0

        # Сколько всего баров доступно
        self.max_steps = len(self.df)

        # Состояние
        self.state = None

    def _prepare_data(self) -> pd.DataFrame:
        """
        Выполняем выбранный метод нормализации. Возвращаем DataFrame такой же длины,
        но с нормализованными признаками.
        """
        df_copy = self.df.copy()

        # Если у вас много столбцов, кроме 'close', можете добавить их в общий список
        # или сделать нормализацию выборочно. Ниже пример для 'close' и 'volume'.
        # Адаптируйте под свои нужды.
        numeric_cols = [c for c in df_copy.columns if c != 'datetime']  # к примеру

        if self.normalization == "none":
            # Ничего не делаем
            pass

        elif self.normalization == "standard":
            # Стандартное (z-score) = (x - mean) / std
            for col in numeric_cols:
                mean_ = df_copy[col].mean()
                std_ = df_copy[col].std()
                if std_ == 0: std_ = 1e-8
                df_copy[col] = (df_copy[col] - mean_) / std_

        elif self.normalization == "minmax":
            # (x - min) / (max - min)
            for col in numeric_cols:
                min_ = df_copy[col].min()
                max_ = df_copy[col].max()
                if max_ - min_ == 0:  # все значения одинаковые
                    df_copy[col] = 0.0
                else:
                    df_copy[col] = (df_copy[col] - min_) / (max_ - min_)

        elif self.normalization == "log_return":
            # Простейший пример лог. доходности только по close.
            # Если хотите - распространите и на другие столбцы
            if 'close' not in numeric_cols:
                raise ValueError("Для 'log_return' должен быть столбец 'close'.")
            df_copy['close'] = np.log(df_copy['close'] / df_copy['close'].shift(1))
            df_copy['close'].fillna(0.0, inplace=True)

        else:
            raise ValueError(f"Неизвестный метод нормализации: {self.normalization}")

        df_copy.dropna(inplace=True)
        df_copy.reset_index(drop=True, inplace=True)

        return df_copy

    def reset(self):
        """
        Сброс среды в начальное состояние. Возвращает первый state (np.array).
        """
        self.balance = self.initial_balance
        self.position = "flat"
        self.open_price = None
        self.done = False
        self.current_step = 0
        self.prev_equity = self.balance

        # Сгенерируем state
        state = self._get_state()
        self.state = state
        return state

    def step(self, action: int):
        """
        action: 0=Hold, 1=Buy (открыть Long), 2=Sell (закрыть Long).
        Возвращает (next_state, reward, done, info).
        """
        if self.done:
            # Если уже done, просто возвращаем текущий state, 0 награду и done
            return self.state, 0.0, True, {}

        # Текущая цена
        current_price = float(self.df['close'].iloc[self.current_step])

        # Запоминаем equity до действия
        old_equity = self._compute_equity(current_price)

        # Применяем действие
        if action == 1:  # Buy
            if self.position == "flat":
                # Открываем Long
                self.position = "long"
                self.open_price = current_price

        elif action == 2:  # Sell
            if self.position == "long":
                # Закрываем Long
                self._close_position(current_price)

        # Посчитаем новый equity
        new_equity = self._compute_equity(current_price)

        # Награда = разница
        reward = new_equity - old_equity

        # Масштабируем/клипуем
        reward *= self.reward_scale
        if self.clip_reward:
            reward = np.clip(reward, -1.0, 1.0)

        # Сохраняем new_equity в prev_equity
        self.prev_equity = new_equity

        # Переходим к следующему шагу
        self.current_step += 1

        # Если вышли за пределы — done
        if self.current_step >= self.max_steps - 1:
            self.done = True

        # Если баланс <= 0 — done (банкрот)
        if self.balance <= 0:
            self.balance = 0
            self.done = True

        # Генерируем next_state
        next_state = self._get_state()
        self.state = next_state

        # Сформируем info
        info = {
            "Balance": self.balance,
            "Position": self.position,
            "OpenPrice": self.open_price if self.open_price else 0.0,
            "Equity": new_equity
        }

        return next_state, reward, self.done, info

    def _close_position(self, close_price: float):
        """
        Закрытие Long-позиции с учётом PnL.
        """
        if self.position == "long" and self.open_price is not None:
            pnl = close_price - self.open_price
            self.balance += pnl

        self.position = "flat"
        self.open_price = None

    def _compute_equity(self, current_price: float) -> float:
        """
        Возвращает equity (текущий баланс + float PnL по открытой позиции).
        """
        equity = self.balance
        if self.position == "long" and self.open_price is not None:
            floating_pnl = (current_price - self.open_price)
            equity += floating_pnl
        return equity

    def _get_state(self):
        """
        Формируем текущее наблюдение (state).
        Если sequence_length=1, просто берём текущую строку df_scaled + флаг позиции.
        Если sequence_length>1, берём окно [current_step-sequence_length+1 : current_step+1].
        """
        start_idx = self.current_step - (self.sequence_length - 1)
        if start_idx < 0:
            # Если мы в самом начале, заполним недостающие шаги копированием первой строки
            start_idx = 0

        end_idx = self.current_step + 1  # не включая
        slice_df = self.df_scaled.iloc[start_idx:end_idx]

        # Если реальных строк меньше, чем sequence_length, дублируем первую строку
        if len(slice_df) < self.sequence_length:
            missing = self.sequence_length - len(slice_df)
            first_row = slice_df.iloc[0:1]
            # Дублируем missing раз
            padding = pd.concat([first_row] * missing, ignore_index=True)
            slice_df = pd.concat([padding, slice_df], ignore_index=True)

        # Превращаем в numpy
        # Допустим, у нас есть несколько столбцов (например, close, volume, ...).
        # slice_df.shape будет (sequence_length, num_features).
        data_np = slice_df.drop(columns=['datetime'],
                                errors='ignore').values if 'datetime' in slice_df.columns else slice_df.values

        # Можно добавить флаг позиции (0 или 1). Если хотите, добавьте в последний столбец.
        pos_flag = 1.0 if self.position == "long" else 0.0

        # Пример: добавим этот флаг в каждый timestep (если LSTM).
        # Если sequence_length=1, будет shape (1, num_features+1).
        # Если LSTM, shape (sequence_length, num_features+1).
        pos_column = np.full((data_np.shape[0], 1), pos_flag, dtype=np.float32)
        data_np = np.hstack([data_np, pos_column])

        return data_np.astype(np.float32)

    def render(self, mode='human'):
        # Для отладки можно распечатывать текущий шаг, баланс и т.д.
        print(f"Step={self.current_step}, Balance={self.balance}, Position={self.position}")

    def close(self):
        pass