import pandas as pd
from talib import abstract
import numpy as np
import os

# def txt_to_dataframe(filepath, delimiter=',', header=0, encoding='utf-8'):
#     """
#     Открывает текстовый файл и преобразует его содержимое в pandas.DataFrame.
#
#     :param filepath: Путь к текстовому файлу
#     :param delimiter: Разделитель столбцов (по умолчанию - табуляция)
#     :param header: Индекс строки, которая будет использована в качестве заголовка (по умолчанию - None)
#     :param encoding: Кодировка файла (по умолчанию - 'utf-8')
#     :return: pandas.DataFrame с данными из текстового файла
#     """
#     try:
#         df = pd.read_csv(filepath, delimiter=delimiter, header=header, encoding=encoding)
#         new_column_names = [
#             'datetime',
#             'open',
#             'high',
#             'low',
#             'close',
#             'volume']
#         df.drop('OpenInt', axis=1, inplace=True)
#         df.columns = new_column_names
#         df.index.name = None
#     except pd.errors.EmptyDataError:
#         print(f"Error reading file: {filepath}")
#         raise
#     return df

def txt_to_dataframe(filepath, delimiter=',', header=0, encoding='utf-8'):
    try:
        df = pd.read_csv(filepath, delimiter=delimiter, header=header, encoding=encoding)
        new_column_names = [
            'datetime',
            'open',
            'high',
            'low',
            'close',
            'volume']
        df.drop('OpenInt', axis=1, inplace=True)
        df.columns = new_column_names
        df.index.name = None
    except Exception as e:  # перехватываем все исключения
        print(f"Error reading file: {filepath}. Error message: {e}")
        df = None  # Возвращаем None в случае ошибки
    return df


def datetime_to_ms_and_set_index(df, datetime_column):
    df[datetime_column] = pd.to_datetime(df[datetime_column]).astype(int) // 10**6 #!ИЗМЕНИТЬ
    df.set_index(datetime_column, inplace=True)
    return df

# Приимает базу данных, возвращает дополненую индикаторами базу данных
def all_candles_with_indicators(df):
    df_0 = df

    work_indicators = {
        # Overlap Studies 1.19 +6
        'BBANDS': abstract.BBANDS(df_0, timeperiod=20, nbdevup=2.0, nbdevdn=2.0),
        # Столбцы: upperband,	middleband, lowerband
        'DEMA21': abstract.DEMA(df_0, timeperiod=21),
        # DEMA (i) = 2 * EMA (i) - EMA (EMA(i)); Лучшая связка -  пересечение 21 и 50
        'DEMA50': abstract.DEMA(df_0, timeperiod=50),
        'EMA25': abstract.EMA(df_0, timeperiod=25),  # Экспоненциальная MA, Лучшая связка -  пересечение 25 и 100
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
        # 'AROONOSC': abstract.AROONOSC(df_0, timeperiod=14), #выдает фигню для нейросетей
        # 'BOP': abstract.BOP(df_0),#значения не очень подходящие для обучения
        # 'CCI': abstract.CCI(df_0, timeperiod=14),
        # 'CMO': abstract.CMO(df_0, timeperiod=14),
        'DX': abstract.DX(df_0, timeperiod=14),
        # 'MACD':	abstract.MACD(df_0, fastperiod=12, slowperiod=26, signalperiod=9), #macd, macdsignal, macdhist
        # 'MACDEXT': abstract.MACDEXT(df_0),#
        # 'MACDFIX': abstract.MACDFIX(df_0),#На выходе тот же MACD, только входные параметры не изменяемые
        # 'MFI': abstract.MFI(df_0), #Нужен volume для расчетов
        'MINUS_DI':	abstract.MINUS_DI(df_0, timeperiod=14),
        'MINUS_DM':	abstract.MINUS_DM(df_0, timeperiod=14),
        # 'MOM':	abstract.MOM(df_0, timeperiod=10), #значения не очень подходящие для обучения
        'PLUS_DI':	abstract.PLUS_DI(df_0, timeperiod=14),
        'PLUS_DM':	abstract.PLUS_DM(df_0, timeperiod=14),
        # 'PPO':	abstract.PPO(df_0, fastperiod=12, slowperiod=26, matype=0),
        # 'ROC':	abstract.ROC(df_0, timeperiod=10),
        # 'ROCP':	abstract.ROCP(df_0, timeperiod=10),
        # 'ROCR':	abstract.ROCR(df_0, timeperiod=10),
        # 'ROCR100':	abstract.ROCR100(df_0, timeperiod=10),
        'RSI':	abstract.RSI(df_0, timeperiod=14),
        # 'STOCH':	abstract.STOCH(df_0, fastk_period=5, slowk_period=3, slowk_matype=0, slowd_period=3, slowd_matype=0),#slowk, slowd
        # 'STOCHF':	abstract.STOCHF(df_0, fastk_period=5, fastd_period=3, fastd_matype=0),#fastk, fastd
        # 'STOCHRSI':	abstract.STOCHRSI(df_0, timeperiod=14, fastk_period=5, fastd_period=3, fastd_matype=0),#fastk, fastd
        # 'TRIX':	abstract.TRIX(df_0, timeperiod=30),
        'ULTOSC':	abstract.ULTOSC(df_0, timeperiod1=7, timeperiod2=14, timeperiod3=28),
        # 'WILLR':	abstract.WILLR(df_0, timeperiod=14),

        # # Volume Indicator Functions 3.3; рабочих в всего 47
        #   'AD':	abstract.AD(df_0),#Нужен volume для расчетов
        #   'ADOSC':	abstract.ADOSC(df_0),#Нужен volume для расчетов
        #   'OBV':	abstract.OBV(df_0),#Нужен volume для расчетов

        # # Volatility Indicators 4.3; рабочих в всего 50
        'ATR':	abstract.ATR(df_0, timeperiod=14),
        'NATR':	abstract.NATR(df_0, timeperiod=14),
        # 'TRANGE': abstract.TRANGE(df_0), #значения не очень подходящие для обучения

        # # Price Transform 5.3; рабочих в всего 54
        'AVGPRICE':	abstract.AVGPRICE(df_0),
        'MEDPRICE':	abstract.MEDPRICE(df_0),
        'TYPPRICE':	abstract.TYPPRICE(df_0),
        'WCLPRICE':	abstract.WCLPRICE(df_0),

        # # Cycle Indicators 6.3; рабочих в всего 60
        'HT_DCPERIOD':	abstract.HT_DCPERIOD(df_0),
        # 'HT_DCPHASE':	abstract.HT_DCPHASE(df_0),
        # 'HT_PHASOR':	abstract.HT_PHASOR(df_0), #inphase, quadrature
        # 'HT_SINE':	abstract.HT_SINE(df_0), #sine, leadsine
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
        # 'BETA':	abstract.BETA(df_0, timeperiod=5),
        'CORREL':	abstract.CORREL(df_0, timeperiod=30),
        'LINEARREG': abstract.LINEARREG(df_0, timeperiod=14),
        # 'LINEARREG_ANGLE': abstract.LINEARREG_ANGLE(df_0, timeperiod=14),
        'LINEARREG_INTERCEPT': abstract.LINEARREG_INTERCEPT(df_0, timeperiod=14),
        # 'LINEARREG_SLOPE': abstract.LINEARREG_SLOPE(df_0, timeperiod=14),
        # 'STDDEV': abstract.STDDEV(df_0, timeperiod=5, nbdev=1), #Не работает
        'TSF': abstract.TSF(df_0, timeperiod=14),
        # 'VAR': abstract.VAR(df_0, timeperiod=5, nbdev=1), #Не работает

        # # Math Transform Functions
        # 'ACOS':	abstract.ACOS(df_0),#Ничего не добавляет
        # 'ASIN':	abstract.ASIN(df_0), #Ничего не добавляет
        'ATAN':	abstract.ATAN(df_0),
        # 'CEIL':	abstract.CEIL(df_0),#Выдает ерунду
        # 'COS':	abstract.COS(df_0),
        # 'COSH':	abstract.COSH(df_0), #Выдает везде 'inf'
        # 'EXP':	abstract.EXP(df_0), #Выдает везде 'inf'
        # 'FLOOR': abstract.FLOOR(df_0),#Выдает ерунду
        'LN': abstract.LN(df_0),
        'LOG10': abstract.LOG10(df_0),
        # 'SIN':	abstract.SIN(df_0),
        # 'SINH':	abstract.SINH(df_0), #Выдает везде 'inf'
        'SQRT':	abstract.SQRT(df_0),
        # 'TAN': abstract.TAN(df_0),
        # 'TANH':	abstract.TANH(df_0), #Выдает везде '1.0'

        # # Math Operator Functions
        'ADD':	abstract.ADD(df_0),
        'DIV':	abstract.DIV(df_0),
        # 'MAX':	abstract.MAX(df_0, timeperiod=30),
        # 'MAXINDEX':	abstract.MAXINDEX(df_0, timeperiod=30),
        # 'MIN':	abstract.MIN(df_0, timeperiod=30),
        # 'MININDEX':	abstract.MININDEX(df_0, timeperiod=30),
        # 'MINMAX':	abstract.MINMAX(df_0, timeperiod=30),#min, max
        # 'MINMAXINDEX':	abstract.MINMAXINDEX(df_0, timeperiod=30), #minidx, maxidx
        'MULT':	abstract.MULT(df_0),
        # 'SUB':	abstract.SUB(df_0), #Выдает ерунду
        'SUM':	abstract.SUM(df_0, timeperiod=30)
    }

    for i in work_indicators:
        df_i = pd.DataFrame(work_indicators[i])
        if df_i.shape[1] == 1:
            df_0[i] = df_i
        else:
            df_0 = pd.concat([df_0, df_i], axis=1)

    return df_0

def normalize_using_pct_change(df):

    # # Подсчет исходного количества строк в DataFrame
    # initial_row_count = df.shape[0]
    # print(f"Количество строк в DataFrame: {initial_row_count}")

    # # Вычисление процентного изменения, и удаление строк с NaN в следующей строчке
    # df_pct_change = df.pct_change()
    # df_removed = df_pct_change[df_pct_change.isna().any(axis=1)]
    # df_normalized = df_pct_change.dropna()

    df_normalized = df.pct_change()
    # df_normalized = df.pct_change().dropna()
    df_normalized.drop(df.index[:100], inplace=True)
    df_normalized.fillna(0.0, inplace=True)

    # # Подсчет количества строк после удаления
    # final_row_count = df_normalized.shape[0]
    # # Вычисление количества удаленных строк
    # removed_rows = initial_row_count - final_row_count
    # print(f"Количество удаленных строк: {removed_rows}")

    # return df_removed
    return df_normalized

# def remove_negative_cols(df):
#     cols_with_neg_values = [col for col in df.columns if (df[col] < 0).any()]
#     print(cols_with_neg_values)
#     df = df.drop(columns=cols_with_neg_values)
#     return df

# def reconstruct_from_pct_change(df, df_normalized):
#     # Получить первый индекс из нормализованного датафрейма
#     first_index = df_normalized.index[0]
#
#     # Получить индекс из исходного датафрейма, который идет перед первым индексом нормализованного датафрейма
#     base_index = df.index[df.index.get_loc(first_index) - 1]
#
#     # Получить базовое значение из исходного датафрейма
#     base_value = df.loc[base_index]
#
#     # Вычислить кумулятивные значения на основе процентных изменений
#     df_reconstructed = (df_normalized + 1).cumprod() * base_value
#
#     return df_reconstructed

def normalize_data(filepath):
    df_origin = txt_to_dataframe(filepath)
    df_origin = datetime_to_ms_and_set_index(df_origin, "datetime")

    df_indicators = all_candles_with_indicators(df_origin)
    df_normalized = normalize_using_pct_change(df_indicators)
    return df_normalized

def reconstruct_from_pct_change(df, df_normalized):
    # Получить первый индекс из нормализованного датафрейма
    first_index = df_normalized.index[0]

    # Получить индекс из исходного датафрейма, который идет перед первым индексом нормализованного датафрейма
    base_index = df.index[df.index.get_loc(first_index) - 1]

    # Получить базовое значение из исходного датафрейма
    base_value = df.loc[base_index]

    # Преобразовать базовое значение и значения в df_normalized в np.float128
    base_value = np.float64(base_value)
    df_normalized = df_normalized.astype(np.float64)

    # Вычислить кумулятивные значения на основе процентных изменений
    df_reconstructed = (df_normalized + 1).cumprod() * base_value

    return df_reconstructed



def process_files(source_folder, target_folder):
    # Убедимся, что целевая папка существует
    if not os.path.exists(target_folder):
        os.makedirs(target_folder)

    # Пройдемся по всем файлам в исходной папке
    for filename in os.listdir(source_folder):
        # Полный путь к файлу
        filepath = os.path.join(source_folder, filename)

        # Пропускаем папки
        if os.path.isdir(filepath):
            continue

        df_origin = txt_to_dataframe(filepath)
        if df_origin is not None:
            # Нормализуем данные
            normalized_data = normalize_data(filepath)

            # Создаем новое имя файла
            base, ext = os.path.splitext(filename)
            new_filename = f"{base}_norm.csv"

            # Полный путь для нового файла
            target_file_path = os.path.join(target_folder, new_filename)

            # Записываем нормализованные данные в новый файл
            normalized_data.to_csv(target_file_path, index=True)
            print(target_file_path)

        else:
            print(f"Could not read data from file: {filepath}")

# process_files(
#     '/Users/olbozh/PycharmProjects/AI_data/stocks-and-etfs-market-data/ETFs',
#     '/Users/olbozh/PycharmProjects/AI_data/NORM_stocks-and-etfs-market-data/NORM_etfs')
#
# process_files(
#     '/Users/olbozh/PycharmProjects/AI_data/stocks-and-etfs-market-data/Stocks',
#     '/Users/olbozh/PycharmProjects/AI_data/NORM_stocks-and-etfs-market-data/NORM_stocks')
#

# filepath = '/Users/olbozh/PycharmProjects/AI_data/stocks-and-etfs-market-data/ETFs/aadr.us.txt'
# df_origin = txt_to_dataframe(filepath)
# df_origin = datetime_to_ms_and_set_index(df_origin, "datetime")
# print(df_origin)
# df_origin.to_csv('review.csv')


#                   ___



# filepath = 'stocks-and-etfs-market-data/Stocks/aa.us.txt'
# df_origin = txt_to_dataframe(filepath)
# df_origin = datetime_to_ms_and_set_index(df_origin, "datetime")
#
# df_indicators = all_candles_with_indicators(df_origin)
# print(df_indicators)
# df_indicators.to_csv('review.csv')
#
# df_normalized = normalize_using_pct_change(df_indicators)
# print(df_normalized)
# df_normalized.to_csv('review_norm.csv')
#
# df_reconstructed = reconstruct_from_pct_change(df_indicators, df_normalized)
# print(df_reconstructed)
# df_reconstructed.to_csv('review_rec.csv')
