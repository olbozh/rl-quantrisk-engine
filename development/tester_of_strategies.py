import pandas as pd
import numpy as np
import talib
from dateutil.relativedelta import relativedelta
import time

class Timer:
    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        self.elapsed_time = self.end_time - self.start_time
        print(f"Время исполнения кода: {self.elapsed_time:.4f} секунд")


with Timer():
    def chandelier_exit(file_path, atr_period=22, atr_multiplier=3.0):
        df = pd.read_csv(file_path, parse_dates=['datatime'])

        atr = talib.ATR(df['high'], df['low'], df['close'], timeperiod=atr_period) * atr_multiplier

        long_stop = df['close'].rolling(window=atr_period).max() - atr
        long_stop_prev = long_stop.shift(1).fillna(long_stop)
        long_stop = np.where(df['close'].shift(1) > long_stop_prev, np.maximum(long_stop, long_stop_prev), long_stop)

        short_stop = df['close'].rolling(window=atr_period).min() + atr
        short_stop_prev = short_stop.shift(1).fillna(short_stop)
        short_stop = np.where(df['close'].shift(1) < short_stop_prev, np.minimum(short_stop, short_stop_prev), short_stop)

        dir_ = np.where(df['close'] > short_stop_prev, 1, np.where(df['close'] < long_stop_prev, -1, np.nan))
        dir_ = pd.Series(dir_).fillna(method='ffill')

        buy_signal = (dir_ == 1) & (dir_.shift(1) == -1)
        sell_signal = (dir_ == -1) & (dir_.shift(1) == 1)

        df['Long Stop'] = np.where(dir_ == 1, long_stop, np.nan)
        df['Long Stop Start'] = np.where(buy_signal, df['Long Stop'], np.nan)
        df['Short Stop'] = np.where(dir_ == -1, short_stop, np.nan)
        df['Short Stop Start'] = np.where(sell_signal, df['Short Stop'], np.nan)

        return df


    def smma(series, length):
        return series.ewm(alpha=1 / length, adjust=False).mean()


    def moving_average(df, length=200, offset=0, ma_type="SMA", smoothing_length=5):
        if ma_type == "SMA":
            ma = talib.SMA(df['close'], timeperiod=length)
        elif ma_type == "EMA":
            ma = talib.EMA(df['close'], timeperiod=length)
        elif ma_type == "SMMA":
            ma = smma(df['close'], length)
        elif ma_type == "WMA":
            ma = talib.WMA(df['close'], timeperiod=length)
        elif ma_type == "VWMA":
            ma = (df['close'] * df['volume']).rolling(window=length).sum() / df['volume'].rolling(window=length).sum()

        smoothed_ma = talib.SMA(ma, timeperiod=smoothing_length)
        df[f"{ma_type}_MA"] = ma.shift(offset)
        df[f"Smoothed_{ma_type}_MA"] = smoothed_ma.shift(offset)

        return df



    file_path = "/Users/olbozh/PycharmProjects/AI_data/test.csv"
    df_ce = chandelier_exit(file_path)
    df_ce_ema = moving_average(df_ce)
    # df_ce_ema.to_csv('test_ce_ema.csv', index=False)

    def buy_or_sell(row):
        if row['Long Stop'] > row['Smoothed_SMA_MA']:
            return 'buy'
        elif row['Short Stop'] < row['Smoothed_SMA_MA']:
            return 'sell'
        else:
            return None

    # Создаем новый столбец 'col5' на основе условий, описанных в функции buy_or_sell
    df_ce_ema['buy_sell'] = df_ce_ema.apply(buy_or_sell, axis=1)


    # Функция для применения условий к каждой строке DataFrame
    def apply_action(df):
        current_action = None
        new_column_values = []

        for index, row in df.iterrows():
            if row['buy_sell'] == 'buy' and current_action != 'buy':
                current_action = 'buy'
                new_column_values.append(current_action)
            elif row['buy_sell'] == 'sell' and current_action != 'sell':
                current_action = 'sell'
                new_column_values.append(current_action)
            else:
                new_column_values.append(None)

        return new_column_values


    # Создаем новый столбец 'col2' на основе правил копирования 'buy' и 'sell'
    df_ce_ema['command'] = apply_action(df_ce_ema)



    # def copy_price(row):
    #     if row['command'] == 'buy' or row['command'] == 'sell':
    #         return row['close']
    #     else:
    #         return None


    def process_dataframe(df):
        # Оставляем только нужные колонки
        df = df[['datatime', 'command', 'close']]

        # Удаляем строки, где 'command' равно None
        df = df[df['command'].notna()]

        # Вычисляем процентное изменение цены
        df['price_change_pct'] = df['close'].pct_change() * 100

        # Умножаем процентное изменение на -1, если 'command' равно 'buy'
        df.loc[df['command'] == 'buy', 'price_change_pct'] *= -1

        return df


    processed_df = process_dataframe(df_ce_ema)

    # Функция для вычисления суммы всех значений в заданном столбце
    def column_sum(df, column_name):
        return df[column_name].sum()

    # Вычисляем сумму значений в столбце 'column1'
    sum_pct = column_sum(processed_df, 'price_change_pct')
    print(f"Сумма значений в столбце 'price_change_pct': {sum_pct}")


    # Функция для вычисления разницы между первой и последней датой в заданном столбце
    def date_difference(df, column_name):
        first_date = df[column_name].min()
        last_date = df[column_name].max()

        difference = relativedelta(last_date, first_date)

        return {
            'days': difference.days + difference.months * 30 + difference.years * 365,
            'months': difference.months + difference.years * 12,
            'years': difference.years
        }


    # Вычисляем разницу между первой и последней датой в столбце 'datatime'
    date_diff = date_difference(processed_df, 'datatime')
    print(f"Разница между первой и последней датой: {date_diff['days']} дней, {date_diff['months']} месяцев, {date_diff['years']} лет")


    def print_average_returns(total_days, total_income):
        average_daily_income = total_income / total_days
        average_monthly_income = average_daily_income * 30
        average_yearly_income = average_daily_income * 365

        print(f"Средняя доходность за день: {average_daily_income:.2f}")
        print(f"Средняя доходность за месяц: {average_monthly_income:.2f}")
        print(f"Средняя доходность за год: {average_yearly_income:.2f}")

    total_days = date_diff['days']
    total_income = sum_pct
    print_average_returns(total_days, total_income)

    # processed_df.to_csv('result.csv', index=False)


