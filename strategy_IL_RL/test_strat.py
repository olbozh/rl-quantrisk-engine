import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# Задаём путь к файлу
file_path = '/Users/olbozh/PycharmProjects/AI_data/strategy_IL_RL/labeled_trades.csv'

# Загружаем данные
df = pd.read_csv(file_path)

# Параметры симуляции
commission_rate = 0.0004  # комиссия 0.04% (на вход и выход)
slippage_pct = 0.0002  # проскальзывание 0.02%

trades = []
position = None
entry_price = 0
entry_side = None  # 'long' или 'short'
entry_time = None

# Проходим по строкам DataFrame
for i, row in df.iterrows():
    signal = row['signal']
    close_price = row['close']
    dt = row['datetime']

    # Если позиции нет, ищем сигнал входа
    if position is None:
        if signal == 'LONG_ENTRY':
            position = 'long'
            entry_price = close_price * (1 + slippage_pct)  # учитываем проскальзывание на входе
            entry_side = 'long'
            entry_time = dt
        elif signal == 'SHORT_ENTRY':
            position = 'short'
            entry_price = close_price * (1 - slippage_pct)
            entry_side = 'short'
            entry_time = dt
    else:
        # Если позиция открыта, проверяем сигнал выхода
        if position == 'long' and signal == 'LONG_EXIT':
            exit_price = close_price * (1 - slippage_pct)
            exit_time = dt
            raw_pnl = exit_price - entry_price
            cost = (entry_price + exit_price) * commission_rate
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
            entry_side = None
            entry_time = None

        elif position == 'short' and signal == 'SHORT_EXIT':
            exit_price = close_price * (1 + slippage_pct)
            exit_time = dt
            raw_pnl = entry_price - exit_price
            cost = (entry_price + exit_price) * commission_rate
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
            entry_side = None
            entry_time = None

# ========================
# 4. Анализ сделок
# ========================

trades_df = pd.DataFrame(trades)

if trades_df.empty:
    print("Сделок не найдено!")
else:
    trades_df['cum_pnl'] = trades_df['real_pnl'].cumsum()
    # Рассчитываем доходность на сделку
    trades_df['return'] = trades_df['real_pnl'] / trades_df['entry_price']
    mean_return = trades_df['return'].mean()
    std_return = trades_df['return'].std()
    sharpe = mean_return / (std_return + 1e-9)

    # Рассчитываем максимальную просадку
    rolling_max = trades_df['cum_pnl'].cummax()
    drawdown = trades_df['cum_pnl'] - rolling_max
    max_drawdown = (drawdown / (rolling_max + 1e-9)).min()

    total_pnl = trades_df['real_pnl'].sum()
    num_trades = len(trades_df)
    win_trades = trades_df[trades_df['real_pnl'] > 0].shape[0]
    win_rate = (win_trades / num_trades) * 100 if num_trades > 0 else 0

    print("Анализ сделок:")
    print(f"Всего сделок: {num_trades}")
    print(f"Win rate: {win_rate:.2f}%")
    print(f"Итоговый PnL: {total_pnl:.4f}")
    print(f"Sharpe Ratio: {sharpe:.4f}")
    print(f"Максимальная просадка: {max_drawdown:.2%}")

    trades_df.to_csv("expert_trades.csv", index=False)

# (Опционально) Визуализация Equity Curve
if not trades_df.empty:
    plt.figure(figsize=(10, 5))
    plt.plot(pd.to_datetime(trades_df['exit_time']), trades_df['cum_pnl'], marker='o')
    plt.xlabel("Дата выхода")
    plt.ylabel("Кумулятивный PnL")
    plt.title("Equity Curve по сделкам")
    plt.grid(True)
    plt.show()