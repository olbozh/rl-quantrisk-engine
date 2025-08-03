import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Замените 'your_file.csv' на путь к вашему файлу
df = pd.read_csv("/Users/olbozh/PycharmProjects/AI_data/historical_klines_from_binance/BTCUSDT_15m_with_indicators.csv", parse_dates=['datetime'])
df.sort_values('datetime', inplace=True)
df.reset_index(drop=True, inplace=True)

# Расчёт лог-доходностей по закрытию
df['log_return'] = np.log(df['close'] / df['close'].shift(1))
df.dropna(inplace=True)

# Генерация сигнала:
# Если SMA6 > SMA14, то сигнал = 1 (бычий вход), иначе 0 (без позиции)
df['signal'] = np.where(df['SMA6'] > df['SMA14'], 1, 0)

# Сдвигаем сигнал на 1, чтобы избежать lookahead bias
df['signal_lag'] = df['signal'].shift(1)
df.dropna(inplace=True)

# Доходность стратегии: если сигнал был 1, то получаем доходность, иначе 0
df['strategy_return'] = df['signal_lag'] * df['log_return']

# Расчёт equity-кривой с начальным капиталом 1000
initial_capital = 1000.0
df['equity'] = initial_capital * np.exp(df['strategy_return'].cumsum())

# Общая доходность
total_return = (df['equity'].iloc[-1] - initial_capital) / initial_capital * 100
print("Total Return: {:.2f}%".format(total_return))
print("Final Equity: {:.2f}".format(df['equity'].iloc[-1]))

# # Построение графика equity-кривой
# plt.figure(figsize=(12, 6))
# plt.plot(df['datetime'], df['equity'], label='Equity Curve')
# plt.xlabel("Date")
# plt.ylabel("Equity")
# plt.title("Strategy Equity Curve")
# plt.legend()
# plt.show()