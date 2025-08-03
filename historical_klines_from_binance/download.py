import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

#########################
# 1. ПОЛЕЗНЫЕ ФУНКЦИИ
#########################

def rma(x, n):
    """
    RMA (Recursive Moving Average), аналог ta.rma в PineScript.
    Формула:
      r[0] = x[0]
      r[i] = (r[i-1]*(n-1) + x[i]) / n
    """
    r = np.zeros_like(x, dtype=float)
    r[0] = x[0]
    for i in range(1, len(x)):
        r[i] = (r[i-1]*(n-1) + x[i]) / n
    return r

def pine_rsi(series, length=14):
    """
    Повторяет логику RSI из PineScript (Wilder’s Smoothing, ta.rma).
    change = close.diff(1)
    up = positive(change)
    down = negative(change)
    upRMA = RMA(up, length)
    downRMA = RMA(down, length)
    RSI = 100 - (100 / (1 + upRMA/downRMA))
    """
    change = series.diff(1)
    up = change.clip(lower=0)
    down = (-change).clip(lower=0)

    up_rma = rma(up.fillna(0).to_numpy(), length)
    down_rma = rma(down.fillna(0).to_numpy(), length)

    rsi = np.zeros_like(up_rma, dtype=float)
    for i in range(len(rsi)):
        if down_rma[i] == 0:
            rsi[i] = 100
        elif up_rma[i] == 0:
            rsi[i] = 0
        else:
            rs = up_rma[i] / down_rma[i]
            rsi[i] = 100 - (100 / (1 + rs))

    return pd.Series(rsi, index=series.index)

def add_pine_rsi_column(df, length=14, price_col='close', rsi_col='myRSI'):
    """
    Если в DataFrame нет колонки rsi_col, рассчитывает PineScript-подобный RSI и добавляет её.
    Возвращает df с новой колонкой.
    """
    if rsi_col not in df.columns:
        df[rsi_col] = pine_rsi(df[price_col], length=length)
    return df

#########################
# 2. СТРАТЕГИЯ + РИСК-МЕНЕДЖМЕНТ
#########################

def backtest_rsi_strategy(df,
                          price_col='close',
                          rsi_col='myRSI',
                          rsi_buy_level=30,
                          rsi_sell_level=70,
                          fraction=0.1,  # доля капитала на сделку
                          leverage=2.0,  # плечо
                          commission=0.0004  # комиссия за сделку (0.04%)
                          ):
    """
    Простейшая логика:
      - Если RSI < rsi_buy_level => позиция = +1 (лонг)
      - Если RSI > rsi_sell_level => позиция = -1 (шорт)
      - Иначе => позиция = 0 (вне рынка)
    Управление капиталом:
      - fraction * capital * leverage = размер позиции (в условных "лотах")
      - При смене позиции учитываем комиссию (commission) на закрытие и на открытие.
        Т.е. 2 * commission от объёма сделки при полном реверсе.
    """

    df = df.copy()  # чтобы не менять оригинал

    # 2.1 Формируем векторную позицию
    # Позиция: 1 (лонг), -1 (шорт), 0 (вне рынка).
    df['Position'] = 0
    df.loc[df[rsi_col] < rsi_buy_level, 'Position'] = 1
    df.loc[df[rsi_col] > rsi_sell_level, 'Position'] = -1

    # 2.2 Доходность инструмента за шаг (pct_change)
    df['Return'] = df[price_col].pct_change().fillna(0)

    # 2.3 Чтобы вход/выход происходил "на следующем баре", сместим позицию:
    # (иначе мы используем информацию текущего бара для этого же бара).
    df['Position_shifted'] = df['Position'].shift(1).fillna(0)

    # 2.4 Считаем доходность стратегии за бар (без комиссии):
    # strategy_return = position_previous_bar * price_return * leverage * fraction_of_capital
    # fraction_of_capital – доля капитала, которую используем.
    # (Векторно считаем "процент" изменения капитала)
    df['StrategyReturn_gross'] = df['Position_shifted'] * df['Return'] * leverage * fraction

    # 2.5 Комиссия (в момент изменения позиции).
    # Когда позиция меняется (например, 0 -> 1, 1 -> -1, и т.д.), платим commission * 2 (закрытие + открытие).
    # Если 0 -> 1, тогда нет закрытия старой позиции (была 0), но для простоты возьмём хотя бы 1 комиссию.
    # Упростим: если position_today != position_yesterday, то комиссия = commission * abs(position_change) * 1 * fraction
    # Но более корректно при реверсе (1 -> -1) учесть 2 * commission.
    # Примерная модель, чтобы показать идею.
    df['Position_change'] = df['Position'].diff().fillna(0).abs()

    # "Объём сделки" ~ fraction * leverage.
    # Допустим, при переходе 1 -> -1: это закрытие лонга + открытие шорта => 2 * commission * fraction * leverage.
    # При переходе 0 -> 1: ~ 1 * commission * fraction * leverage.
    # Для упрощения сделаем формулу:
    df['Commission'] = 2 * commission * fraction * leverage * (df['Position_change'] > 0).astype(int)

    # Но если переход 0 -> 1 (или 0 -> -1) – это 1 * commission, а не 2.
    # Учтём это условно:
    #   - 1 -> -1 => Position_change=2 => 2 * commission
    #   - 0 -> 1 => Position_change=1 => 1 * commission
    # Чтобы реализовать:
    df['Commission'] = commission * fraction * leverage * df['Position_change'] * 1.0

    # 2.6 Чистая доходность стратегии за бар
    # gross - commission
    df['StrategyReturn_net'] = df['StrategyReturn_gross'] - df['Commission']

    # 2.7 Кумулятивная доходность в процентах
    # Начнём с начального капитала, например, 10000 USD
    initial_capital = 10000.0

    # "Процент изменения" = StrategyReturn_net
    # Преобразуем в мультипликатор: (1 + StrategyReturn_net)
    # Накапливаем в "equity_curve"
    df['Equity'] = initial_capital * (1 + df['StrategyReturn_net']).cumprod()

    return df

#########################
# 3. АНАЛИЗ РЕЗУЛЬТАТОВ
#########################

def analyze_performance(df):
    """
    Считает основные метрики:
      - Итоговый капитал
      - Доходность (итог - 1)
      - Max Drawdown
      - Годовая доходность
      - Sharpe Ratio (годовой, упрощённый)
    Предполагается, что у df есть колонка 'Equity' и 'StrategyReturn_net'.
    """
    final_equity = df['Equity'].iloc[-1]
    total_return = final_equity / df['Equity'].iloc[0] - 1

    # Max Drawdown
    equity_peak = df['Equity'].cummax()
    drawdown = (df['Equity'] - equity_peak) / equity_peak
    max_dd = drawdown.min()

    # Для 15-минутных баров в году ~ 24*4*365 = 35040
    bars_per_year = 24 * 4 * 365

    # Средняя доходность за бар
    mean_bar_return = df['StrategyReturn_net'].mean()
    # Стандартное отклонение доходности за бар
    std_bar_return = df['StrategyReturn_net'].std()

    # Примерная годовая доходность (из средней доходности за бар)
    annual_return = (1 + mean_bar_return)**bars_per_year - 1 if mean_bar_return > -1 else -1

    # Годовой Sharpe
    sharpe_ratio = 0
    if std_bar_return != 0:
        sharpe_ratio = (mean_bar_return / std_bar_return) * np.sqrt(bars_per_year)

    print("===== РЕЗУЛЬТАТЫ СТРАТЕГИИ =====")
    print(f"Итоговый капитал: {final_equity:,.2f} USD")
    print(f"Общая доходность: {total_return*100:.2f}%")
    print(f"Макс. просадка (Max Drawdown): {max_dd*100:.2f}%")
    print(f"Годовая доходность (примерно): {annual_return*100:.2f}%")
    print(f"Годовой Sharpe Ratio (упрощённый): {sharpe_ratio:.2f}")

#########################
# 4. ПОСТРОЕНИЕ ГРАФИКОВ
#########################

def plot_results(df, price_col='close'):
    """
    Строит:
      1) График цены с позициями (Buy/Sell метки)
      2) График капитала (Equity)
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    # 4.1 График цены
    ax1.plot(df.index, df[price_col], label='Price', color='black', alpha=0.8)
    ax1.set_ylabel('Price')
    ax1.set_title('Price & Strategy Equity')

    # Покажем точки, где позиция меняется (из 0 в 1, из 1 в -1 и т.д.)
    position_change = df['Position'].diff().fillna(0)
    buy_signals = df[position_change > 0]
    sell_signals = df[position_change < 0]

    ax1.scatter(buy_signals.index, buy_signals[price_col], marker='^', color='green', s=100, label='Buy/Long')
    ax1.scatter(sell_signals.index, sell_signals[price_col], marker='v', color='red', s=100, label='Sell/Short')

    ax1.legend(loc='upper left')
    ax1.grid(True)

    # 4.2 График капитала (Equity)
    ax2.plot(df.index, df['Equity'], label='Equity', color='blue', alpha=0.8)
    ax2.set_ylabel('Equity')
    ax2.grid(True)
    ax2.legend(loc='upper left')

    plt.tight_layout()
    plt.show()

#########################
# 5. ОБЪЕДИНЯЕМ ВСЁ ВМЕСТЕ
#########################

def main(csv_file):
    # 1) Загружаем CSV
    df = pd.read_csv(csv_file)

    # Предполагаем, что datetime в миллисекундах:
    df['datetime'] = pd.to_datetime(df['datetime'], unit='ms')
    df.set_index('datetime', inplace=True)
    df.sort_index(inplace=True)

    # 2) Добавляем PineScript-подобный RSI (если нет)
    df = add_pine_rsi_column(df, length=14, price_col='close', rsi_col='myRSI')

    # 3) Бэктест стратегии с управлением капиталом
    #    Параметры fraction=0.1 (10% капитала), leverage=2, commission=0.0004 (0.04%)
    df_backtest = backtest_rsi_strategy(
        df,
        price_col='close',
        rsi_col='myRSI',
        rsi_buy_level=30,
        rsi_sell_level=70,
        fraction=0.1,
        leverage=2.0,
        commission=0.0004
    )

    # 4) Анализируем результаты
    analyze_performance(df_backtest)

    # 5) Строим графики
    plot_results(df_backtest, price_col='close')

if __name__ == '__main__':
    csv_path = "/Users/olbozh/PycharmProjects/AI_data/historical_klines_from_binance/APTUSDT_15m_with_indicators.csv"
    main(csv_path)