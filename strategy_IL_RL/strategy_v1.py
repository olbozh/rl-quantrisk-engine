import pandas as pd
import numpy as np


# Задаём путь к файлу
file_path = '/Users/olbozh/PycharmProjects/AI_data/historical_klines_from_binance/APTUSDT_15m_with_indicators.csv'

# Загружаем данные
df = pd.read_csv(file_path)

# Приведём столбец datetime к формату времени (если он в миллисекундах, например)
df['datetime'] = pd.to_datetime(df['datetime'], unit='ms')
# Приведение Bollinger Bands к числовому типу, если требуется
df['upperband'] = pd.to_numeric(df['upperband'], errors='coerce')
df['middleband'] = pd.to_numeric(df['middleband'], errors='coerce')
df['lowerband'] = pd.to_numeric(df['lowerband'], errors='coerce')


# # Выводим информацию о данных
# print("Структура DataFrame:")
# print(df.info())
# print("\nПервые 5 строк:")
# print(df.head())



# Предположим, что DataFrame 'df' уже содержит все необходимые индикаторы
# Например, 'EMA25', 'EMA100', 'middleband', 'ADX', 'RSI', 'volume', 'ATR', 'close'

# Зададим эмпирические пороги
ADX_THRESHOLD = 25
RSI_OVERBOUGHT = 70
RSI_OVERSOLD = 30
VOLUME_THRESHOLD = df['volume'].median()  # можно адаптировать, например, использовать квантиль
ATR_MAX = df['ATR'].quantile(0.9)  # отсекаем аномально волатильные свечи

# Инициализируем столбцы для сигналов
df['signal'] = 'NONE'

# Функция для поиска пересечений EMA (сдвигаем на 1 для сравнения предыдущей свечи)
df['EMA25_prev'] = df['EMA25'].shift(1)
df['EMA100_prev'] = df['EMA100'].shift(1)

# Лонг сигнал: пересечение EMA25 снизу вверх + цена выше средней Bollinger + тренд подтвержден ADX + ликвидность и умеренная волатильность
long_condition = (
    (df['EMA25_prev'] < df['EMA100_prev']) & (df['EMA25'] >= df['EMA100']) &  # кроссовер вверх
    (df['close'] > df['middleband']) &  # цена выше средней Bollinger
    (df['ADX'] > ADX_THRESHOLD) &      # подтверждение тренда
    (df['volume'] > VOLUME_THRESHOLD) &  # достаточный объём
    (df['ATR'] < ATR_MAX)              # волатильность в норме
)

# Для простоты в примере — выход по обратному кроссоверу или по RSI (перекупленность)
exit_condition = (
    ((df['EMA25_prev'] > df['EMA100_prev']) & (df['EMA25'] <= df['EMA100'])) |
    (df['RSI'] > RSI_OVERBOUGHT)
)

# Проставляем сигналы
df.loc[long_condition, 'signal'] = 'LONG_ENTRY'
df.loc[exit_condition, 'signal'] = 'LONG_EXIT'

# Аналогичные условия можно задать для шортов (при необходимости)
# Например:
short_condition = (
    (df['EMA25_prev'] > df['EMA100_prev']) & (df['EMA25'] <= df['EMA100']) &
    (df['close'] < df['middleband']) &
    (df['ADX'] > ADX_THRESHOLD) &
    (df['volume'] > VOLUME_THRESHOLD) &
    (df['ATR'] < ATR_MAX)
)
short_exit_condition = (
    ((df['EMA25_prev'] < df['EMA100_prev']) & (df['EMA25'] >= df['EMA100'])) |
    (df['RSI'] < RSI_OVERSOLD)
)
df.loc[short_condition, 'signal'] = 'SHORT_ENTRY'
df.loc[short_exit_condition, 'signal'] = 'SHORT_EXIT'

# Убираем временные колонки
df.drop(columns=['EMA25_prev', 'EMA100_prev'], inplace=True)

# Оставляем только нужные столбцы для стратегии
final_columns = [
    'datetime', 'open', 'high', 'low', 'close', 'volume',
    'upperband', 'middleband', 'lowerband',
    'EMA25', 'EMA100', 'ADX', 'RSI', 'ATR', 'signal'
]

df_final = df[final_columns]
# Пример сохранения итогового DataFrame с размеченными сигналами
df_final.to_csv("labeled_trades.csv", index=False)

