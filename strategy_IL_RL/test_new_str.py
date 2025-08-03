import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------
# ПАРАМЕТРЫ СТРАТЕГИИ
# --------------------------
CSV_PATH = "/Users/olbozh/PycharmProjects/AI_data/historical_klines_from_binance/APTUSDT_15m_with_indicators.csv"

DAILY_SMA_PERIOD = 20       # период для дневной скользящей средней (тренд-фильтр)
LOOKBACK_BARS = 3           # за сколько 15-мин баров смотрим хай/лоу для пробоя
RISK_REWARD_RATIO = 2.0     # соотношение тейка к стопу (1:2)
STOP_BUFFER = 0.0           # если хотим небольшой буфер, можно поставить 0.001 и т.п.

# --- ВАЖНО ---
# Вход по пробою на следующем баре (чтобы избежать пика "внутри" бара),
# стоп и тейк ставим сразу при входе.


def main():
    # ШАГ 1. Загрузка исходных 15-мин данных
    df_15m = pd.read_csv(CSV_PATH)

    # Преобразуем дату из миллисекунд
    df_15m['datetime'] = pd.to_datetime(df_15m['datetime'], unit='ms')
    df_15m.sort_values('datetime', inplace=True)
    df_15m.reset_index(drop=True, inplace=True)

    # Добавляем колонку date (только дата, без времени) — понадобится для группировки в дневные свечи
    df_15m['date'] = df_15m['datetime'].dt.date

    # ШАГ 2. Строим дневные данные (open, high, low, close, volume), чтобы фильтровать тренд
    # Группируем по date
    daily_df = df_15m.groupby('date').agg({
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }).reset_index()

    # Преобразуем date обратно в datetime (чтобы удобнее сдвигать и мёрджить)
    daily_df['date'] = pd.to_datetime(daily_df['date'])

    # ШАГ 3. Считаем дневную скользящую среднюю (SMA) для фильтра тренда
    daily_df['daily_SMA'] = daily_df['close'].rolling(window=DAILY_SMA_PERIOD).mean()

    # Фильтр тренда: если close > daily_SMA => восходящий тренд, иначе нисходящий
    # Чтобы не было "заглядывания вперёд" в тот же день, сместим SMA на 1 день назад
    # (т.е. для торговли в день D мы используем значение SMA, известное на закрытии дня D-1)
    daily_df['trend'] = np.where(daily_df['close'] > daily_df['daily_SMA'], 1, -1)
    daily_df['trend_shifted'] = daily_df['trend'].shift(1)

    # ШАГ 4. Мёрджим тренд обратно в 15-мин DataFrame (для каждого 15-мин бара смотрим тренд пред. дня)
    # Сначала объединим по дате
    df_15m['date_dt'] = pd.to_datetime(df_15m['date'])
    daily_df.rename(columns={'date': 'daily_date'}, inplace=True)
    merged_df = pd.merge(df_15m, daily_df[['daily_date','trend_shifted']],
                         left_on='date_dt', right_on='daily_date', how='left')

    # Уберём дни, где тренд_shifted NaN (самое начало)
    merged_df.dropna(subset=['trend_shifted'], inplace=True)
    merged_df.reset_index(drop=True, inplace=True)

    # ШАГ 5. Генерация сигналов на 15-мин based on breakout
    # Логика:
    # - Смотрим на последние LOOKBACK_BARS баров (high/low).
    # - Если "глобальный тренд" (trend_shifted) == 1 (вверх),
    #   и текущий close > max( close[-LOOKBACK_BARS:] ), => пробой вверх => buy
    # - Если "глобальный тренд" == -1 (вниз),
    #   и текущий close < min( close[-LOOKBACK_BARS:] ), => пробой вниз => short
    # Вход в сделку на следующем баре по цене open.

    merged_df['signal'] = 0

    for i in range(LOOKBACK_BARS, len(merged_df)):
        trend_val = merged_df.loc[i, 'trend_shifted']
        recent_closes = merged_df.loc[i - LOOKBACK_BARS:i - 1, 'close']
        max_close = recent_closes.max()
        min_close = recent_closes.min()
        curr_close = merged_df.loc[i, 'close']

        if trend_val == 1:
            # тренд вверх, ищем пробой вверх
            if curr_close > max_close:
                merged_df.loc[i, 'signal'] = 1  # buy
        elif trend_val == -1:
            # тренд вниз, ищем пробой вниз
            if curr_close < min_close:
                merged_df.loc[i, 'signal'] = -1  # short

    # ШАГ 6. Бэктест: входим на следующем баре по open, ставим стоп и тейк
    # Правило:
    # - Если signal=1 (LONG) => вход на open следующего бара
    #   stop = entry - (entry - min_low_of_lookback) [или просто берем ATR, но для примера - локальный swing]
    #   take = entry + (entry - stop)*RISK_REWARD_RATIO
    # - Аналогично для short
    # - Если стоп или тейк не достигнуты внутри дня, закрываем позицию в последний бар дня по close.

    # Чтобы упростить, в один день может быть только одна сделка (не скальпируем каждые 15 мин).
    # Когда вошли, игнорируем сигналы до конца дня.

    def simulate_trades_15m(df):
        trades = []
        in_position = False
        entry_price = None
        stop_price = None
        take_price = None
        direction = 0
        entry_time = None

        # "текущий" день, чтобы знать, когда закрыть сделку в конце дня
        current_day = None

        for i in range(len(df) - 1):  # до предпоследнего (т.к. вход на i+1)
            row = df.iloc[i]
            next_row = df.iloc[i+1]  # вход/исполнение на open следующего бара

            day_i = row['date']  # date типа YYYY-MM-DD
            if current_day is None:
                current_day = day_i

            # Если мы переходим в новый день и у нас открыта позиция, закрываем по close предыдущего бара
            if in_position and day_i != current_day:
                # Закрытие по close "предыдущего бара" (т.е. row.close)
                exit_price = row['close']
                profit = (exit_price - entry_price) * direction
                trades.append({
                    'entry_time': entry_time,
                    'exit_time': row['datetime'],
                    'direction': direction,
                    'entry_price': entry_price,
                    'exit_price': exit_price,
                    'profit': profit
                })
                in_position = False
                entry_price = None
                stop_price = None
                take_price = None
                direction = 0
                entry_time = None

            current_day = day_i

            # Если не в позиции, смотрим сигнал
            if not in_position:
                sig = row['signal']
                if sig != 0:
                    # Определяем цены входа на следующем баре
                    entry_p = next_row['open']
                    # Расчёт стопа и тейка
                    if sig == 1:
                        # Для стопа возьмём минимум за LOOKBACK_BARS баров (пример swing-low)
                        recent_lows = df.loc[max(0, i - LOOKBACK_BARS):i, 'low']
                        swing_low = recent_lows.min()
                        stop_p = entry_p - (entry_p - swing_low) - STOP_BUFFER
                        risk = entry_p - stop_p
                        take_p = entry_p + risk * RISK_REWARD_RATIO
                    else:  # sig == -1
                        # Аналогично для шорта, берём максимум за LOOKBACK_BARS баров
                        recent_highs = df.loc[max(0, i - LOOKBACK_BARS):i, 'high']
                        swing_high = recent_highs.max()
                        stop_p = entry_p + (swing_high - entry_p) + STOP_BUFFER
                        risk = stop_p - entry_p
                        take_p = entry_p - risk * RISK_REWARD_RATIO

                    # Зафиксируем сделку
                    in_position = True
                    direction = sig  # 1 (long) или -1 (short)
                    entry_price = entry_p
                    stop_price = stop_p
                    take_price = take_p
                    entry_time = next_row['datetime']
            else:
                # Если в позиции, проверяем, не сработал ли стоп или тейк в текущем баре (по High/Low)
                # Т.к. мы смотрим 15-мин бары, внутри бара цена могла коснуться стопа/тейка.
                # Будем считать: если HIGH >= take (для лонга) или LOW <= stop (для лонга), и наоборот для шорта
                high_ = row['high']
                low_ = row['low']

                if direction == 1:
                    # Лонг
                    # Если low_ <= stop_price, сработал стоп
                    # Если high_ >= take_price, сработал тейк
                    if low_ <= stop_price and high_ >= take_price:
                        # Если в одном баре коснулись и стопа, и тейка,
                        # обычно считается, что первым делом сработает стоп или тейк
                        # (реальный порядок зависит от реальной цены внутри бара).
                        # Допустим, приоритет у тейка (или наоборот).
                        # Выберем упрощённо приоритет тейка:
                        exit_price = take_price
                        profit = (exit_price - entry_price)
                    elif high_ >= take_price:
                        exit_price = take_price
                        profit = (exit_price - entry_price)
                    elif low_ <= stop_price:
                        exit_price = stop_price
                        profit = (exit_price - entry_price)
                    else:
                        exit_price = None
                        profit = 0
                else:
                    # Шорт
                    if high_ >= stop_price and low_ <= take_price:
                        # бар коснулся и стопа, и тейка
                        # выберем приоритет стопа (или тейка), пусть будет тейк для симметрии
                        exit_price = take_price
                        profit = (entry_price - exit_price)
                    elif low_ <= take_price:
                        exit_price = take_price
                        profit = (entry_price - exit_price)
                    elif high_ >= stop_price:
                        exit_price = stop_price
                        profit = (entry_price - exit_price)
                    else:
                        exit_price = None
                        profit = 0

                if exit_price is not None:
                    # Закрываем сделку
                    trades.append({
                        'entry_time': entry_time,
                        'exit_time': row['datetime'],
                        'direction': direction,
                        'entry_price': entry_price,
                        'exit_price': exit_price,
                        'profit': profit
                    })
                    in_position = False
                    entry_price = None
                    stop_price = None
                    take_price = None
                    direction = 0
                    entry_time = None

        # Если в конце массива осталась открытая позиция — закрываем по последнему close
        if in_position:
            last_row = df.iloc[-1]
            exit_price = last_row['close']
            if direction == 1:
                profit = (exit_price - entry_price)
            else:
                profit = (entry_price - exit_price)
            trades.append({
                'entry_time': entry_time,
                'exit_time': last_row['datetime'],
                'direction': direction,
                'entry_price': entry_price,
                'exit_price': exit_price,
                'profit': profit
            })

        trades_df = pd.DataFrame(trades)
        return trades_df

    trades_df = simulate_trades_15m(merged_df)

    # ШАГ 7. Аналитика результатов
    if len(trades_df) == 0:
        print("Сделок не было по заданным условиям.")
        return

    # Кумулятивная прибыль
    trades_df['cumulative_profit'] = trades_df['profit'].cumsum()

    total_trades = len(trades_df)
    total_profit = trades_df['profit'].sum()
    avg_profit = trades_df['profit'].mean() if total_trades > 0 else 0
    win_rate = (trades_df['profit'] > 0).mean() * 100 if total_trades > 0 else 0

    # max drawdown по кумулятивной прибыли
    running_max = trades_df['cumulative_profit'].cummax()
    drawdowns = running_max - trades_df['cumulative_profit']
    max_dd = drawdowns.max()

    print("=== ПАРАМЕТРЫ СТРАТЕГИИ ===")
    print(f" DAILY_SMA_PERIOD = {DAILY_SMA_PERIOD}")
    print(f" LOOKBACK_BARS = {LOOKBACK_BARS}")
    print(f" RISK_REWARD_RATIO = {RISK_REWARD_RATIO}")
    print(f" STOP_BUFFER = {STOP_BUFFER}\n")

    print("=== РЕЗУЛЬТАТЫ БЭКТЕСТА ===")
    print(f"Число сделок: {total_trades}")
    print(f"Суммарная прибыль: {total_profit:.4f}")
    print(f"Средняя прибыль на сделку: {avg_profit:.4f}")
    print(f"Win rate: {win_rate:.2f}%")
    print(f"Максимальная просадка: {max_dd:.4f}")

    # Посмотрим на первые сделки
    print("\nПримеры сделок:")
    print(trades_df.head(10))

    # График эквити
    plt.figure(figsize=(10, 5))
    plt.plot(trades_df['exit_time'], trades_df['cumulative_profit'], marker='o', label='Equity')
    plt.title("Кумулятивная прибыль по сделкам")
    plt.xlabel("Время выхода")
    plt.ylabel("Прибыль")
    plt.grid(True)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()