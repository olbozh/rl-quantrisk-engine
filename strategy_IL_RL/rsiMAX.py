import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------------
# ПАРАМЕТРЫ СТРАТЕГИИ
# --------------------------------
RSI_LOWER = 30
RSI_UPPER = 70
RSI_PART_EXIT = 50
STOP_LOSS_PCT = 0.02    # 2% стоп-лосс
TRAIL_STOP_MULT = 0.02  # 2% трейлинг
COMMISSION_RATE = 0.0004
SLIPPAGE_RATE = 0.0002
INITIAL_CAPITAL = 1000.0

# NEW: доля капитала, инвестируемая в каждую новую сделку
POSITION_SIZE = 0.2  # 20% от текущего equity

# --------------------------------
# ЗАГРУЗКА ДАННЫХ
# --------------------------------
file_path = '/Users/olbozh/PycharmProjects/AI_data/historical_klines_from_binance/APTUSDT_15m_with_indicators.csv'
df = pd.read_csv(file_path)

df['datetime'] = pd.to_datetime(df['datetime'], unit='ms', errors='coerce')
df.dropna(subset=['datetime','close','RSI'], inplace=True)
df.sort_values(by='datetime', inplace=True)
df.reset_index(drop=True, inplace=True)

# --------------------------------
# РАЗМЕТКА СИГНАЛОВ
# --------------------------------
df['signal'] = 'NONE'
df['RSI_prev'] = df['RSI'].shift(1)

long_entry_condition = (
    (df['RSI_prev'] < RSI_LOWER) & (df['RSI'] >= RSI_LOWER)
)
short_entry_condition = (
    (df['RSI_prev'] > RSI_UPPER) & (df['RSI'] <= RSI_UPPER)
)

df.loc[long_entry_condition, 'signal'] = 'LONG_ENTRY'
df.loc[short_entry_condition, 'signal'] = 'SHORT_ENTRY'

# --------------------------------
# МАШИНА СОСТОЯНИЙ
# --------------------------------
position_state = 'NONE'
side = None           # 'long' или 'short'
entry_time = None
entry_price = 0.0
stop_price = 0.0
trail_stop = None
shares = 0.0          # кол-во купленных/проданных единиц
qty_fraction = 1.0    # 1.0 = полный объём, 0.5 = половина

current_equity = INITIAL_CAPITAL
trades = []

def close_trade(exit_time, exit_price, fraction, reason=''):
    """
    fraction - какая часть текущих shares мы закрываем (1.0 или 0.5).
    """
    global current_equity, shares, position_state, side

    close_shares = shares * fraction
    raw_pnl = 0.0
    if side == 'long':
        raw_pnl = close_shares * (exit_price - entry_price)
    else:  # side == 'short'
        raw_pnl = close_shares * (entry_price - exit_price)

    # Комиссия (упрощённо)
    cost = (entry_price + exit_price) * close_shares * COMMISSION_RATE
    real_pnl = raw_pnl - cost

    current_equity += real_pnl

    trades.append({
        'side': side,
        'entry_time': entry_time,
        'entry_price': entry_price,
        'exit_time': exit_time,
        'exit_price': exit_price,
        'shares_closed': close_shares,
        'raw_pnl': raw_pnl,
        'real_pnl': real_pnl,
        'fraction': fraction,
        'reason': reason
    })

    # Уменьшаем shares
    shares -= close_shares
    if abs(shares) < 1e-12:
        # Позиция полностью закрыта
        position_state = 'NONE'
        side = None

for i, row in df.iterrows():
    dt = row['datetime']
    close_price = row['close']
    rsi = row['RSI']
    rsi_prev = row['RSI_prev']
    signal = row['signal']

    if position_state == 'NONE':
        # Попытка входа
        if signal == 'LONG_ENTRY':
            position_state = 'LONG_FULL'
            side = 'long'
            entry_time = dt
            # Считаем, сколько капитала вкладываем
            position_notional = current_equity * POSITION_SIZE
            # С учётом проскальзывания
            actual_entry_price = close_price * (1 + SLIPPAGE_RATE)
            shares = position_notional / actual_entry_price

            entry_price = actual_entry_price
            stop_price = entry_price * (1 - STOP_LOSS_PCT)
            trail_stop = entry_price * (1 - TRAIL_STOP_MULT)

        elif signal == 'SHORT_ENTRY':
            position_state = 'SHORT_FULL'
            side = 'short'
            entry_time = dt
            position_notional = current_equity * POSITION_SIZE
            actual_entry_price = close_price * (1 - SLIPPAGE_RATE)
            shares = position_notional / actual_entry_price

            entry_price = actual_entry_price
            stop_price = entry_price * (1 + STOP_LOSS_PCT)
            trail_stop = entry_price * (1 + TRAIL_STOP_MULT)

    elif position_state == 'LONG_FULL':
        # Стоп-лосс
        if close_price <= stop_price:
            exit_price = stop_price
            close_trade(dt, exit_price, fraction=1.0, reason='StopLoss')
            continue

        # Трейлинг-стоп
        # Если цена обновляет максимум, сдвигаем trail_stop
        if close_price > entry_price:
            new_trail = close_price * (1 - TRAIL_STOP_MULT)
            if new_trail > trail_stop:
                trail_stop = new_trail

        if close_price <= trail_stop:
            exit_price = trail_stop
            close_trade(dt, exit_price, fraction=1.0, reason='TrailStop')
            continue

        # Частичный выход на RSI=50
        if rsi_prev < RSI_PART_EXIT and rsi >= RSI_PART_EXIT:
            exit_price = close_price * (1 - SLIPPAGE_RATE)
            close_trade(dt, exit_price, fraction=0.5, reason='PartExit')
            position_state = 'LONG_HALF'

        # Полный выход на RSI=70
        if rsi_prev < RSI_UPPER and rsi >= RSI_UPPER:
            exit_price = close_price * (1 - SLIPPAGE_RATE)
            close_trade(dt, exit_price, fraction=1.0, reason='RSI70Exit')
            continue

    elif position_state == 'LONG_HALF':
        # Стоп-лосс (на оставшуюся половину)
        if close_price <= stop_price:
            exit_price = stop_price
            close_trade(dt, exit_price, fraction=1.0, reason='StopLoss')
            continue

        # Трейлинг-стоп
        if close_price > entry_price:
            new_trail = close_price * (1 - TRAIL_STOP_MULT)
            if new_trail > trail_stop:
                trail_stop = new_trail

        if close_price <= trail_stop:
            exit_price = trail_stop
            close_trade(dt, exit_price, fraction=1.0, reason='TrailStop')
            continue

        # Полный выход на RSI=70
        if rsi_prev < RSI_UPPER and rsi >= RSI_UPPER:
            exit_price = close_price * (1 - SLIPPAGE_RATE)
            close_trade(dt, exit_price, fraction=1.0, reason='RSI70Exit')
            continue

    elif position_state == 'SHORT_FULL':
        # Стоп-лосс
        if close_price >= stop_price:
            exit_price = stop_price
            close_trade(dt, exit_price, fraction=1.0, reason='StopLoss')
            continue

        # Трейлинг-стоп для шорта
        if close_price < entry_price:
            new_trail = close_price * (1 + TRAIL_STOP_MULT)
            if new_trail < trail_stop:
                trail_stop = new_trail

        if close_price >= trail_stop:
            exit_price = trail_stop
            close_trade(dt, exit_price, fraction=1.0, reason='TrailStop')
            continue

        # Частичный выход при RSI=50 (сверху вниз)
        if rsi_prev > RSI_PART_EXIT and rsi <= RSI_PART_EXIT:
            exit_price = close_price * (1 + SLIPPAGE_RATE)
            close_trade(dt, exit_price, fraction=0.5, reason='PartExit')
            position_state = 'SHORT_HALF'

        # Полный выход при RSI=30
        if rsi_prev > RSI_LOWER and rsi <= RSI_LOWER:
            exit_price = close_price * (1 + SLIPPAGE_RATE)
            close_trade(dt, exit_price, fraction=1.0, reason='RSI30Exit')
            continue

    elif position_state == 'SHORT_HALF':
        if close_price >= stop_price:
            exit_price = stop_price
            close_trade(dt, exit_price, fraction=1.0, reason='StopLoss')
            continue

        if close_price < entry_price:
            new_trail = close_price * (1 + TRAIL_STOP_MULT)
            if new_trail < trail_stop:
                trail_stop = new_trail

        if close_price >= trail_stop:
            exit_price = trail_stop
            close_trade(dt, exit_price, fraction=1.0, reason='TrailStop')
            continue

        if rsi_prev > RSI_LOWER and rsi <= RSI_LOWER:
            exit_price = close_price * (1 + SLIPPAGE_RATE)
            close_trade(dt, exit_price, fraction=1.0, reason='RSI30Exit')
            continue

# --------------------------------
# АНАЛИЗ СДЕЛОК
# --------------------------------
trades_df = pd.DataFrame(trades)
if trades_df.empty:
    print("Нет сделок. Возможно, условия слишком строгие.")
else:
    # Кумулятивный PnL
    trades_df['cum_pnl'] = trades_df['real_pnl'].cumsum()

    # Посчитаем equity после каждой сделки
    eq_list = []
    eq = INITIAL_CAPITAL
    for idx, row in trades_df.iterrows():
        eq += row['real_pnl']
        eq_list.append(eq)
    trades_df['equity_after_trade'] = eq_list

    # Max drawdown
    rolling_max = trades_df['equity_after_trade'].cummax()
    dd = (trades_df['equity_after_trade'] - rolling_max) / (rolling_max + 1e-9)
    max_drawdown = dd.min()

    # Доходность на сделку (в relative terms от notional?)
    # Условно считаем, что return = real_pnl / (entry_price*shares)
    trades_df['position_notional'] = trades_df['entry_price'] * trades_df['shares_closed']
    trades_df['return'] = trades_df['real_pnl'] / (trades_df['position_notional'] + 1e-9)

    mean_return = trades_df['return'].mean()
    std_return = trades_df['return'].std()
    sharpe = mean_return / (std_return + 1e-9)

    final_equity = eq_list[-1]
    total_gain_pct = (final_equity - INITIAL_CAPITAL) / INITIAL_CAPITAL * 100

    print("===== RSI MEAN-REVERSION + PARTIAL EXIT + TRAIL STOP + DYNAMIC SIZE =====")
    print(f"Всего сделок (включая частичные): {len(trades_df)}")
    print(f"Финальная Equity: {final_equity:.2f} (прирост {total_gain_pct:.2f}%)")
    print(f"Sharpe Ratio: {sharpe:.4f}")
    print(f"Макс. просадка: {max_drawdown:.2%}")

    # Сохраняем
    trades_df.to_csv("rsi_trades_dynamic.csv", index=False)

    # Визуализация
    plt.figure(figsize=(10,5))
    plt.plot(pd.to_datetime(trades_df['exit_time']), trades_df['equity_after_trade'], marker='o')
    plt.title("RSI Mean-Reversion + Partial Exit + Trailing Stop + Dynamic Position Size")
    plt.xlabel("Дата выхода")
    plt.ylabel("Equity")
    plt.grid(True)
    plt.show()