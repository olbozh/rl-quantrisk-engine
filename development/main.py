# from binance.spot import Spot as Client

import pandas as pd
from datetime import datetime
import numpy as np
import csv
import os

# from binance.client import Client
from binance import Client, ThreadedWebsocketManager, ThreadedDepthCacheManager #Это раньше работало

import talib
from talib import abstract

apikey = ""
secretkey = ""
client = Client(apikey, secretkey)

tf_in_ms = {
    '1m': 60000,
    '3m': 180000,
    '5m': 300000,
    '15m': 900000,
    '30m': 1800000,
    '1h': 3600000,
    '2h': 7200000,
    '4h': 14400000,
    '6h': 21600000,
    '8h': 28800000,
    '12h': 43200000,
    '1d': 86400000,
    '3d': 259200000,
    '1w': 604800000
}

tf_client_binance = {
    '1m': client.KLINE_INTERVAL_1MINUTE,
    '3m': client.KLINE_INTERVAL_3MINUTE,
    '5m': client.KLINE_INTERVAL_5MINUTE,
    '15m': client.KLINE_INTERVAL_15MINUTE,
    '30m': client.KLINE_INTERVAL_30MINUTE,
    '1h': client.KLINE_INTERVAL_1HOUR,
    '2h': client.KLINE_INTERVAL_2HOUR,
    '4h': client.KLINE_INTERVAL_4HOUR,
    '6h': client.KLINE_INTERVAL_6HOUR,
    '8h': client.KLINE_INTERVAL_8HOUR,
    '12h': client.KLINE_INTERVAL_12HOUR,
    '1d': client.KLINE_INTERVAL_1DAY,
    '3d': client.KLINE_INTERVAL_3DAY,
    '1w': client.KLINE_INTERVAL_1WEEK
}


# Принимает пару и таймфрейм, возвращает базу данных за все время торгов
def all_candles(pair, time_frame):
    klines = client.get_historical_klines(pair, tf_client_binance.get(time_frame), '3 Jen, 2008')
    columns_klines = [
        'datatime',
        'open',
        'high',
        'low',
        'close',
        'volume',  # Индикатор объема - колличество участвовавшее в сделках за период
        'close datatime',
        'quote asset volume',  # Txn, объем в USDT
        'number of trades',
        'taker buy base asset volume',  # *
        'taker buy quote asset volume',  # **
        'unused field, ignore']
    # * taker_buy_base_asset_volume = maker_sell_base_asset_volume
    # * taker_sell_base_asset_volume = maker_buy_base_asset_volume
    # volume = taker_buy_base_asset_volume + taker_sell_base_asset_volume = maker_buy_base_asset_volume + maker_sell_base_asset_volume
    df = pd.DataFrame(klines, columns=columns_klines)

    for i in list(df.columns):
        if 'datatime' in i:
            df[i] = pd.to_datetime(df[i], unit='ms')
        else:
            df[i] = df[i].astype('float')

    # df['taker sell base asset volume'] = df['volume'] - df['taker buy base asset volume']
    # df['taker sell quote asset volume'] = df['quote asset volume'] - df['taker buy quote asset volume']
    df.drop(columns=['close datatime', 'unused field, ignore', 'taker buy base asset volume',
                     'quote asset volume', 'number of trades', 'taker buy quote asset volume'], axis=1, inplace=True)
    return df

# print(all_candles('BTCUSDT', '1d'))
all_candles('BTCUSDT', '15m').to_csv('test(all_candles).csv', index=False)


# Приимает базу данных, возвращает дополненую индикаторами базу данных
def all_candles_with_indicators(pair_i, time_frame_i):
    df_0 = all_candles(pair_i, time_frame_i)

    work_indicators = {
        # Overlap Studies 1.19 +6
        'BBANDS': abstract.BBANDS(df_0, timeperiod=20, nbdevup=2.0, nbdevdn=2.0),
        # Столбцы: upperband,	middleband, lowerband
        'DEMA21': abstract.DEMA(df_0, timeperiod=21),
        # DEMA (i) = 2 * EMA (i) - EMA (EMA(i)); Лучшая связка -  пересечение 21 и 50
        'DEMA50': abstract.DEMA(df_0, timeperiod=50),
        'EMA25': abstract.EMA(df_0, timeperiod=25),  # Экспоненциальная MA, Лучшая связка - пересечение 25 и 100
        'EMA100': abstract.EMA(df_0, timeperiod=100),
        'HT_TRENDLINE': abstract.HT_TRENDLINE(df_0),  # Инфы почти нет
        'KAMA30': abstract.KAMA(df_0, timeperiod=30),
        'MA34': abstract.MA(df_0, timeperiod=34, matype=0),
        'MA55': abstract.MA(df_0, timeperiod=55, matype=0),
        'MA89': abstract.MA(df_0, timeperiod=89, matype=0),
        # 'MAMA':	abstract.MAMA(df_0), #! Столбцы: mama, fama; Выдает ошибку
        # 'MAVP':	abstract.MAVP(df_0), #! Вообще не существует
        # 'MIDPOINT14':	abstract.MIDPOINT(df_0, timeperiod=14), #! Много нулей
        # 'MIDPRICE14':	abstract.MIDPRICE(df_0, timeperiod=14), #! high, low; Много нулей
        # 'SAR':	abstract.SAR(df_0, acceleration=0.0, maximum=0.0), # high, low; Много нулей
        # 'SAREXT':	abstract.SAREXT(df_0, startvalue=0.0, offsetonreverse=0.0, accelerationinitlong=0.0, accelerationlong=0.0, accelerationmaxlong=0.0, accelerationinitshort=0.0, accelerationshort=0.0, accelerationmaxshort=0.0), # high, low; В стоке показует такие же результаты как SAR, требует дитальной настройки
        'SMA6': abstract.SMA(df_0, timeperiod=6),
        'SMA14': abstract.SMA(df_0, timeperiod=14),
        'SMA52': abstract.SMA(df_0, timeperiod=52),
        'T3': abstract.T3(df_0, timeperiod=5, vfactor=1.0),
        'TEMA30': abstract.TEMA(df_0, timeperiod=30),  # Быстро реагирует, но больше ложных
        'TRIMA10': abstract.TRIMA(df_0, timeperiod=10),
        'WMA15': abstract.WMA(df_0, timeperiod=15),  # Взвешенная скользящая средняя
        'WMA30': abstract.WMA(df_0, timeperiod=30),
        'WMA60': abstract.WMA(df_0, timeperiod=60),

        # # Momentum Indicator Functions 2.28 +2; рабочих в всего 44
        'ADX': abstract.ADX(df_0, timeperiod=14),
        'ADXR':	abstract.ADXR(df_0, timeperiod=14),
        # 'APO': abstract.APO(df_0, fastperiod=12, slowperiod=26, matype=0),
        # 'AROON': abstract.AROON(df_0, timeperiod=14), #aroondown, aroonup
        'AROONOSC': abstract.AROONOSC(df_0, timeperiod=14),
        'BOP': abstract.BOP(df_0),
        'CCI': abstract.CCI(df_0, timeperiod=14),
        'CMO': abstract.CMO(df_0, timeperiod=14),
        'DX': abstract.DX(df_0, timeperiod=14),
        'MACD':	abstract.MACD(df_0, fastperiod=12, slowperiod=26, signalperiod=9), #macd, macdsignal, macdhist
        # 'MACDEXT': abstract.MACDEXT(df_0),#
        # 'MACDFIX': abstract.MACDFIX(df_0),#На выходе тот же MACD, только входные параметры не изменяемые
        # 'MFI': abstract.MFI(df_0), #Нужен volume для расчетов
        'MINUS_DI':	abstract.MINUS_DI(df_0, timeperiod=14),
        'MINUS_DM':	abstract.MINUS_DM(df_0, timeperiod=14),
        'MOM':	abstract.MOM(df_0, timeperiod=10),
        'PLUS_DI':	abstract.PLUS_DI(df_0, timeperiod=14),
        'PLUS_DM':	abstract.PLUS_DM(df_0, timeperiod=14),
        'PPO':	abstract.PPO(df_0, fastperiod=12, slowperiod=26, matype=0),
        'ROC':	abstract.ROC(df_0, timeperiod=10),
        'ROCP':	abstract.ROCP(df_0, timeperiod=10),
        'ROCR':	abstract.ROCR(df_0, timeperiod=10),
        'ROCR100':	abstract.ROCR100(df_0, timeperiod=10),
        'RSI':	abstract.RSI(df_0, timeperiod=14),
        'STOCH':	abstract.STOCH(df_0, fastk_period=5, slowk_period=3, slowk_matype=0, slowd_period=3, slowd_matype=0),#slowk, slowd
        'STOCHF':	abstract.STOCHF(df_0, fastk_period=5, fastd_period=3, fastd_matype=0),#fastk, fastd
        # 'STOCHRSI':	abstract.STOCHRSI(df_0, timeperiod=14, fastk_period=5, fastd_period=3, fastd_matype=0),#fastk, fastd
        'TRIX':	abstract.TRIX(df_0, timeperiod=30),
        'ULTOSC':	abstract.ULTOSC(df_0, timeperiod1=7, timeperiod2=14, timeperiod3=28),
        'WILLR':	abstract.WILLR(df_0, timeperiod=14),

        # # Volume Indicator Functions 3.3; рабочих в всего 47
        #   'AD':	abstract.AD(df_0),#Нужен volume для расчетов
        #   'ADOSC':	abstract.ADOSC(df_0),#Нужен volume для расчетов
        #   'OBV':	abstract.OBV(df_0),#Нужен volume для расчетов

        # # Volatility Indicators 4.3; рабочих в всего 50
        'ATR':	abstract.ATR(df_0, timeperiod=14),
        'NATR':	abstract.NATR(df_0, timeperiod=14),
        'TRANGE': abstract.TRANGE(df_0),

        # # Price Transform 5.3; рабочих в всего 54
        'AVGPRICE':	abstract.AVGPRICE(df_0),
        'MEDPRICE':	abstract.MEDPRICE(df_0),
        'TYPPRICE':	abstract.TYPPRICE(df_0),
        'WCLPRICE':	abstract.WCLPRICE(df_0),

        # # Cycle Indicators 6.3; рабочих в всего 60
        'HT_DCPERIOD':	abstract.HT_DCPERIOD(df_0),
        'HT_DCPHASE':	abstract.HT_DCPHASE(df_0),
        'HT_PHASOR':	abstract.HT_PHASOR(df_0), #inphase, quadrature
        'HT_SINE':	abstract.HT_SINE(df_0), #sine, leadsine
        # 'HT_TRENDMODE':	abstract.HT_TRENDMODE(df_0),

        # # Pattern Recognition
        #   'CDL2CROWS':	abstract.CDL2CROWS(df_0),
        #   'CDL3BLACKCROWS':	abstract.CDL3BLACKCROWS(df_0),
        #   'CDL3INSIDE':	abstract.CDL3INSIDE(df_0),
        #   'CDL3LINESTRIKE':	abstract.CDL3LINESTRIKE(df_0),
        #   'CDL3OUTSIDE':	abstract.CDL3OUTSIDE(df_0),
        #   'CDL3STARSINSOUTH':	abstract.CDL3STARSINSOUTH(df_0),
        #   'CDL3WHITESOLDIERS':	abstract.CDL3WHITESOLDIERS(df_0),
        #   'CDLABANDONEDBABY':	abstract.CDLABANDONEDBABY(df_0),
        #   'CDLADVANCEBLOCK':	abstract.CDLADVANCEBLOCK(df_0),
        #   'CDLBELTHOLD':	abstract.CDLBELTHOLD(df_0),
        #   'CDLBREAKAWAY':	abstract.CDLBREAKAWAY(df_0),
        #   'CDLCLOSINGMARUBOZU':	abstract.CDLCLOSINGMARUBOZU(df_0),
        #   'CDLCONCEALBABYSWALL':	abstract.CDLCONCEALBABYSWALL(df_0),
        #   'CDLCOUNTERATTACK':	abstract.CDLCOUNTERATTACK(df_0),
        #   'CDLDARKCLOUDCOVER':	abstract.CDLDARKCLOUDCOVER(df_0),
        #   'CDLDOJI':	abstract.CDLDOJI(df_0),
        #   'CDLDOJISTAR':	abstract.CDLDOJISTAR(df_0),
        #   'CDLDRAGONFLYDOJI':	abstract.CDLDRAGONFLYDOJI(df_0),
        #   'CDLENGULFING':	abstract.CDLENGULFING(df_0),
        #   'CDLEVENINGDOJISTAR':	abstract.CDLEVENINGDOJISTAR(df_0),
        #   'CDLEVENINGSTAR':	abstract.CDLEVENINGSTAR(df_0),
        #   'CDLGAPSIDESIDEWHITE':	abstract.CDLGAPSIDESIDEWHITE(df_0),
        #   'CDLGRAVESTONEDOJI':	abstract.CDLGRAVESTONEDOJI(df_0),
        #   'CDLHAMMER':	abstract.CDLHAMMER(df_0),
        #   'CDLHANGINGMAN':	abstract.CDLHANGINGMAN(df_0),
        #   'CDLHARAMI':	abstract.CDLHARAMI(df_0),
        #   'CDLHARAMICROSS':	abstract.CDLHARAMICROSS(df_0),
        #   'CDLHIGHWAVE':	abstract.CDLHIGHWAVE(df_0),
        #   'CDLHIKKAKE':	abstract.CDLHIKKAKE(df_0),
        #   'CDLHIKKAKEMOD':	abstract.CDLHIKKAKEMOD(df_0),
        #   'CDLHOMINGPIGEON':	abstract.CDLHOMINGPIGEON(df_0),
        #   'CDLIDENTICAL3CROWS':	abstract.CDLIDENTICAL3CROWS(df_0),
        #   'CDLINNECK':	abstract.CDLINNECK(df_0),
        #   'CDLINVERTEDHAMMER':	abstract.CDLINVERTEDHAMMER(df_0),
        #   'CDLKICKING':	abstract.CDLKICKING(df_0),
        #   'CDLKICKINGBYLENGTH':	abstract.CDLKICKINGBYLENGTH(df_0),
        #   'CDLLADDERBOTTOM':	abstract.CDLLADDERBOTTOM(df_0),
        #   'CDLLONGLEGGEDDOJI':	abstract.CDLLONGLEGGEDDOJI(df_0),
        #   'CDLLONGLINE':	abstract.CDLLONGLINE(df_0),
        #   'CDLMARUBOZU':	abstract.CDLMARUBOZU(df_0),
        #   'CDLMATCHINGLOW':	abstract.CDLMATCHINGLOW(df_0),
        #   'CDLMATHOLD':	abstract.CDLMATHOLD(df_0),
        #   'CDLMORNINGDOJISTAR':	abstract.CDLMORNINGDOJISTAR(df_0),
        #   'CDLMORNINGSTAR':	abstract.CDLMORNINGSTAR(df_0),
        #   'CDLONNECK':	abstract.CDLONNECK(df_0),
        #   'CDLPIERCING':	abstract.CDLPIERCING(df_0),
        #   'CDLRICKSHAWMAN':	abstract.CDLRICKSHAWMAN(df_0),
        #   'CDLRISEFALL3METHODS':	abstract.CDLRISEFALL3METHODS(df_0),
        #   'CDLSEPARATINGLINES':	abstract.CDLSEPARATINGLINES(df_0),
        #   'CDLSHOOTINGSTAR':	abstract.CDLSHOOTINGSTAR(df_0),
        #   'CDLSHORTLINE':	abstract.CDLSHORTLINE(df_0),
        #   'CDLSPINNINGTOP':	abstract.CDLSPINNINGTOP(df_0),
        #   'CDLSTALLEDPATTERN':	abstract.CDLSTALLEDPATTERN(df_0),
        #   'CDLSTICKSANDWICH':	abstract.CDLSTICKSANDWICH(df_0),
        #   'CDLTAKURI':	abstract.CDLTAKURI(df_0),
        #   'CDLTASUKIGAP':	abstract.CDLTASUKIGAP(df_0),
        #   'CDLTHRUSTING':	abstract.CDLTHRUSTING(df_0),
        #   'CDLTRISTAR':	abstract.CDLTRISTAR(df_0),
        #   'CDLUNIQUE3RIVER':	abstract.CDLUNIQUE3RIVER(df_0),
        #   'CDLUPSIDEGAP2CROWS':	abstract.CDLUPSIDEGAP2CROWS(df_0),
        #   'CDLXSIDEGAP3METHODS':	abstract.CDLXSIDEGAP3METHODS(df_0),

        # # Statistic Functions
        'BETA':	abstract.BETA(df_0, timeperiod=5),
        'CORREL':	abstract.CORREL(df_0, timeperiod=30),
        'LINEARREG': abstract.LINEARREG(df_0, timeperiod=14),
        'LINEARREG_ANGLE': abstract.LINEARREG_ANGLE(df_0, timeperiod=14),
        'LINEARREG_INTERCEPT': abstract.LINEARREG_INTERCEPT(df_0, timeperiod=14),
        'LINEARREG_SLOPE': abstract.LINEARREG_SLOPE(df_0, timeperiod=14),
        # 'STDDEV': abstract.STDDEV(df_0, timeperiod=5, nbdev=1), #Не работает
        'TSF': abstract.TSF(df_0, timeperiod=14),
        # 'VAR': abstract.VAR(df_0, timeperiod=5, nbdev=1), #Не работает

        # # Math Transform Functions
        # 'ACOS':	abstract.ACOS(df_0),#Ничего не добавляет
        # 'ASIN':	abstract.ASIN(df_0), #Ничего не добавляет
        'ATAN':	abstract.ATAN(df_0),
        'CEIL':	abstract.CEIL(df_0),
        'COS':	abstract.COS(df_0),
        # 'COSH':	abstract.COSH(df_0), #Выдает везде 'inf'
        # 'EXP':	abstract.EXP(df_0), #Выдает везде 'inf'
        'FLOOR': abstract.FLOOR(df_0),
        'LN': abstract.LN(df_0),
        'LOG10': abstract.LOG10(df_0),
        'SIN':	abstract.SIN(df_0),
        # 'SINH':	abstract.SINH(df_0), #Выдает везде 'inf'
        'SQRT':	abstract.SQRT(df_0),
        'TAN': abstract.TAN(df_0),
        # 'TANH':	abstract.TANH(df_0), #Выдает везде '1.0'

        # # Math Operator Functions
        'ADD':	abstract.ADD(df_0),
        'DIV':	abstract.DIV(df_0),
        # 'MAX':	abstract.MAX(df_0, timeperiod=30),
        # 'MAXINDEX':	abstract.MAXINDEX(df_0, timeperiod=30),
        # 'MIN':	abstract.MIN(df_0, timeperiod=30),
        # 'MININDEX':	abstract.MININDEX(df_0, timeperiod=30),
        'MINMAX':	abstract.MINMAX(df_0, timeperiod=30),#min, max
        # 'MINMAXINDEX':	abstract.MINMAXINDEX(df_0, timeperiod=30), #minidx, maxidx
        'MULT':	abstract.MULT(df_0),
        'SUB':	abstract.SUB(df_0),
        'SUM':	abstract.SUM(df_0, timeperiod=30)
    }

    for i in work_indicators:
        df_i = pd.DataFrame(work_indicators[i])
        if df_i.shape[1] == 1:
            df_0[i] = df_i
        else:
            df_0 = pd.concat([df_0, df_i], axis=1)

    return df_0

# all_candles_with_indicators('BNBUSDT', '1d')
# all_candles_with_indicators('BTCUSDT', '1m').to_csv('test.csv', index=False)

# Принимает тикер и датафрейм, возвращает нормальный
def all_candles_with_indicators_normal(ticker, time_frame):
    df0 = all_candles_with_indicators(ticker, time_frame)
    df0 = df0.fillna(0.0)
    df = pd.DataFrame()
    df['datatime'] = df0['datatime']

    for cols in list(df0.columns)[1:]:
        a = df0[cols].tolist()
        b = []
        # n = 0
        for n in range(len(a)):
            if a[n] != 0:
                b.append((1 - (a[n - 1] / a[n])) * 100)
            else:
                b.append(0)
            # n += 1
        df[cols] = b

    df = df.iloc[100:, :]
    df = df.set_index('datatime')
    # лучший пример
    # a = [1, 2, 3, 4, 5, 6, 7]
    # b = []
    # for i in a:
    #   b.append(i**2)
    return df

# all_candles_with_indicators_normal('BTCUSDT', '1h')



# Сохарение определенного графика с индикаторами
# Использовать для получения файла с мелкими таймфреймами, из-за большого веса одного файла
def one_pair_to_csv( ticker, time_frame_ticker, normal = True ):
  direct = '/content/drive/MyDrive/'
  path_dir = direct + time_frame_ticker

  if not normal:
    part_name_file = '_' + time_frame_ticker + '.csv'
    if not os.path.exists( path_dir ):
      os.mkdir( path_dir )
    path = path_dir + '/' + ticker + part_name_file
    all_candles_with_indicators( ticker, time_frame_ticker).to_csv( path, index = True )
  else:
    path_dir += '_normal'
    part_name_file = '_' + time_frame_ticker  + '_normal.csv'
    if not os.path.exists( path_dir ):
      os.mkdir( path_dir )
    path = path_dir + '/' + ticker + part_name_file
    all_candles_with_indicators_normal( ticker, time_frame_ticker ).to_csv( path, index = True )

def BTC_ETH_BNB(tf):
  one_pair_to_csv('BTCUSDT', tf, normal = True)
  one_pair_to_csv('BTCUSDT', tf, normal = False)
  one_pair_to_csv('ETHUSDT', tf, normal = True)
  one_pair_to_csv('ETHUSDT', tf, normal = False)
  one_pair_to_csv('BNBUSDT', tf, normal = True)
  one_pair_to_csv('BNBUSDT', tf, normal = False)

# BTC_ETH_BNB('1h')

# Принимает таблицу и добавляет столбцы со значениями в %
def add_rows_to_df(df_for_mod):
    for cols in list(df_for_mod.columns):

        if not 'datatime' in cols:
            index_new_cols = df_for_mod.columns.get_loc(cols) + 1
            name_new_cols = cols + ' %%%%'
            df_for_mod.insert(index_new_cols, name_new_cols, 0.0)

            for n in range(df_for_mod.shape[0] - 1):  # df_for_mod[name_new_cols]:
                if df_for_mod.loc[n + 1][cols] != 0 and df_for_mod.loc[n][cols] != 0:
                    func_for_new_cols = ((df_for_mod.loc[n + 1][cols] - df_for_mod.loc[n][cols]) * 100) / \
                                        df_for_mod.loc[n + 1][cols]
                    # df_for_mod.loc[df_for_mod[name_new_cols] == 0, name_new_cols] = func_for_new_cols
                    df_for_mod.at[n + 1, name_new_cols] = func_for_new_cols
    return df_for_mod

# add_rows_to_df(all_candles('BTCUSDT', '1d'))
# add_rows_to_df(all_candles_with_indicators('ADAUSDT', '1d')) #loc must be int, не работает


# Возвращает список всех торговых пар с USDT
def pairs():

  all_tickers = pd.DataFrame(client.get_ticker())
  usdt = all_tickers[all_tickers.symbol.str.contains('USDT')]
  up_down = usdt[~( (usdt.symbol.str.contains('UP')) | (usdt.symbol.str.contains('DOWN')) | (usdt.symbol.str.contains('BEAR')) | (usdt.symbol.str.contains('BULL')) ) ]
  work = list(up_down.symbol)

  i=0
  while i < len(work):
    if work[i].startswith('USD') or work[i].startswith('BUSD'):
      del(work[i])
    else:
      i+=1

  return work

# pairs()


# Запрашивает таймфрейм и нормальность, сохраняет все пары в одну папку в формате csv
def pairs_to_csv(time_frame_ticker, normal=False):
    direct = '/content/drive/MyDrive/'
    path_dir = direct + time_frame_ticker

    if not normal:
        part_name_file = '_' + time_frame_ticker + '.csv'
        if not os.path.exists( path_dir ):
            os.mkdir( path_dir )
        for ticker in pairs():
            path = path_dir + '/' + ticker + part_name_file
            all_candles_with_indicators( ticker, time_frame_ticker).to_csv( path, index = True )
    else:
        path_dir += '_normal'
        part_name_file = '_' + time_frame_ticker  + '_normal.csv'
        if not os.path.exists( path_dir ):
            os.mkdir( path_dir )
        for ticker in pairs():
            path = path_dir + '/' + ticker + part_name_file
            all_candles_with_indicators_normal( ticker, time_frame_ticker ).to_csv( path, index = True )

# pairs_to_csv('3d', normal = True)


