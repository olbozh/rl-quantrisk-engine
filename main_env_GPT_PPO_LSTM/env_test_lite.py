import pandas as pd
import numpy as np
import os
import csv

class TradingEnv:
    """
    Упрощённая среда, читает CSV с колонками [time, close, volume].
    Действия: 0=Hold, 1=Buy, 2=Sell.
    Если позиция 1 (куплено), агент получает награду пропорционально текущей цене.
    """

    def __init__(self, csv_file):
        if not os.path.isfile(csv_file):
            raise FileNotFoundError(f"Файл '{csv_file}' не найден.")

        self.df = pd.read_csv(csv_file)
        # Конвертируем в numpy для скорости
        self.data = self.df[['close', 'volume']].values  # shape=(N,2)

        self.length = len(self.data)
        self.current_step = 0
        self.position = 0  # 0=нет позиции, 1=куплено (продажу опустим)

    def reset(self):
        self.current_step = 0
        self.position = 0
        return self._get_state()

    def step(self, action):
        """
        action ∈ {0=Hold, 1=Buy, 2=Sell}
        Возврат: (next_state, reward, done, info)
        """
        # Применяем действие
        if action == 1:  # Buy
            self.position = 1
        elif action == 2:  # Sell
            self.position = 0

        # Рассчитаем награду (очень упрощённо):
        # если позиция=1 -> награда = (current_close / 100) - 1.0 (или что-то похожее)
        close = self.data[self.current_step, 0]
        if self.position == 1:
            reward = (close - 100) * 0.001  # или другой коэффициент
        else:
            reward = 0.0

        self.current_step += 1
        done = (self.current_step >= self.length)

        next_state = self._get_state()
        info = {"step": self.current_step, "close": close}
        return next_state, reward, done, info

    def _get_state(self):
        """
        Возвращаем [close, volume, position] как float32
        """
        if self.current_step >= self.length:
            # Если вышли за пределы, пусть будет повтор последней строки
            idx = self.length - 1
        else:
            idx = self.current_step

        close = self.data[idx, 0]
        volume = self.data[idx, 1]
        return np.array([close, volume, float(self.position)], dtype=np.float32)