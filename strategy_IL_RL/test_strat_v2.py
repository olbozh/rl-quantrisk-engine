import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Путь к CSV, где есть колонки:
# datetime, open, high, low, close, volume, RSI (и любые другие)
file_path = '/Users/olbozh/PycharmProjects/AI_data/historical_klines_from_binance/APTUSDT_15m_with_indicators.csv'

# Загружаем данные
df = pd.read_csv(file_path)

# Приводим столбец datetime к формату времени (если он в миллисекундах)
# Если у тебя уже нормальный формат, убери unit='ms'
df['datetime'] = pd.to_datetime(df['datetime'], unit='ms', errors='coerce')

# Удаляем возможные NaN
df.dropna(subset=['datetime', 'close', 'RSI'], inplace=True)

# Сортируем по дате, чтобы точно идти по времени
df.sort_values(by='datetime', inplace=True)
df.reset_index(drop=True, inplace=True)

# ------------------------------
# ПАРАМЕТРЫ СТРАТЕГИИ
# ------------------------------
RSI_LOWER = 30
RSI_UPPER = 70
EXIT_LEVEL = 50  # при каком RSI выходим из позиции
COMMISSION_RATE = 0.0004  # комиссия 0.04% на вход и выход
SLIPPAGE_RATE = 0.0002    # проскальзывание 0.02% на вход и выход

# ------------------------------
# РАЗМЕТКА СИГНАЛОВ
# ------------------------------
df['signal'] = 'NONE'

# Логика входа:
# 1) Лонг: RSI падает <30, а затем пересекает 30 снизу вверх
# 2) Шорт: RSI растет >70, а затем пересекает 70 сверху вниз

# Чтобы ловить пересечения, смотрим shift(1)
df['RSI_prev'] = df['RSI'].shift(1)

# Лонг, когда RSI_prev < 30, а RSI >= 30
long_entry_condition = (
    (df['RSI_prev'] < RSI_LOWER) & (df['RSI'] >= RSI_LOWER)
)

# Выход из лонга, когда RSI достигает EXIT_LEVEL
long_exit_condition = (
    (df['RSI_prev'] < EXIT_LEVEL) & (df['RSI'] >= EXIT_LEVEL)
)

# Шорт, когда RSI_prev > 70, а RSI <= 70
short_entry_condition = (
    (df['RSI_prev'] > RSI_UPPER) & (df['RSI'] <= RSI_UPPER)
)

# Выход из шорта, когда RSI опускается до EXIT_LEVEL
short_exit_condition = (
    (df['RSI_prev'] > EXIT_LEVEL) & (df['RSI'] <= EXIT_LEVEL)
)

df.loc[long_entry_condition, 'signal'] = 'LONG_ENTRY'
df.loc[long_exit_condition, 'signal'] = 'LONG_EXIT'
df.loc[short_entry_condition, 'signal'] = 'SHORT_ENTRY'
df.loc[short_exit_condition, 'signal'] = 'SHORT_EXIT'

# ------------------------------
# СИМУЛЯЦИЯ СДЕЛОК
# ------------------------------
trades = []
position = None
entry_price = 0
entry_time = None
entry_side = None

for i, row in df.iterrows():
    rsi_val = row['RSI']
    close_price = row['close']
    signal = row['signal']
    dt = row['datetime']

    if position is None:
        # Ищем вход
        if signal == 'LONG_ENTRY':
            position = 'long'
            entry_price = close_price * (1 + SLIPPAGE_RATE)
            entry_time = dt
            entry_side = 'long'
        elif signal == 'SHORT_ENTRY':
            position = 'short'
            entry_price = close_price * (1 - SLIPPAGE_RATE)
            entry_time = dt
            entry_side = 'short'
    else:
        # Есть открытая позиция
        if position == 'long' and signal == 'LONG_EXIT':
            exit_price = close_price * (1 - SLIPPAGE_RATE)
            exit_time = dt
            raw_pnl = exit_price - entry_price
            cost = (entry_price + exit_price) * COMMISSION_RATE
            real_pnl = raw_pnl - cost

            trades.append({
                'side': 'long',
                'entry_time': entry_time,
                'entry_price': entry_price,
                'exit_time': exit_time,
                'exit_price': exit_price,
                'raw_pnl': raw_pnl,
                'real_pnl': real_pnl
            })
            position = None
            entry_price = 0
            entry_time = None
            entry_side = None

        elif position == 'short' and signal == 'SHORT_EXIT':
            exit_price = close_price * (1 + SLIPPAGE_RATE)
            exit_time = dt
            raw_pnl = entry_price - exit_price
            cost = (entry_price + exit_price) * COMMISSION_RATE
            real_pnl = raw_pnl - cost

            trades.append({
                'side': 'short',
                'entry_time': entry_time,
                'entry_price': entry_price,
                'exit_time': exit_time,
                'exit_price': exit_price,
                'raw_pnl': raw_pnl,
                'real_pnl': real_pnl
            })
            position = None
            entry_price = 0
            entry_time = None
            entry_side = None

trades_df = pd.DataFrame(trades)
if trades_df.empty:
    print("Сделок нет. Возможно, условия входа/выхода не выполнялись.")
else:
    # ------------------------------
    # АНАЛИЗ СДЕЛОК
    # ------------------------------
    trades_df['cum_pnl'] = trades_df['real_pnl'].cumsum()
    trades_df['return'] = trades_df['real_pnl'] / abs(trades_df['entry_price'])

    mean_return = trades_df['return'].mean()
    std_return = trades_df['return'].std()
    sharpe = mean_return / (std_return + 1e-9)

    # Max Drawdown
    rolling_max = trades_df['cum_pnl'].cummax()
    drawdown = trades_df['cum_pnl'] - rolling_max
    max_drawdown = (drawdown / (rolling_max + 1e-9)).min()

    total_pnl = trades_df['real_pnl'].sum()
    num_trades = len(trades_df)
    win_trades = (trades_df['real_pnl'] > 0).sum()
    win_rate = (win_trades / num_trades) * 100 if num_trades > 0 else 0

    print("===== РЕЗУЛЬТАТЫ RSI-СТРАТЕГИИ =====")
    print(f"Всего сделок: {num_trades}")
    print(f"Прибыльных сделок: {win_trades} ({win_rate:.2f}%)")
    print(f"Итоговый PnL: {total_pnl:.4f}")
    print(f"Sharpe Ratio: {sharpe:.4f}")
    print(f"Максимальная просадка: {max_drawdown:.2%}")

    # Сохраняем сделки
    trades_df.to_csv("rsi_trades.csv", index=False)

    # ------------------------------
    # Визуализация Equity Curve
    # ------------------------------
    plt.figure(figsize=(10, 5))
    plt.plot(pd.to_datetime(trades_df['exit_time']), trades_df['cum_pnl'], marker='o')
    plt.xlabel("Дата выхода")
    plt.ylabel("Кумулятивный PnL")
    plt.title("Equity Curve (RSI Mean-Reversion Strategy)")
    plt.grid(True)
    plt.show()