import pandas as pd
from talib import abstract
import numpy as np

def txt_to_dataframe(filepath, delimiter=',', header=0, encoding='utf-8'):
    """
    Открывает текстовый файл и преобразует его содержимое в pandas.DataFrame.

    :param filepath: Путь к текстовому файлу
    :param delimiter: Разделитель столбцов (по умолчанию - табуляция)
    :param header: Индекс строки, которая будет использована в качестве заголовка (по умолчанию - None)
    :param encoding: Кодировка файла (по умолчанию - 'utf-8')
    :return: pandas.DataFrame с данными из текстового файла
    """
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

def normalize_using_pct_change(data):
    normalized_data = data.pct_change().dropna()
    return normalized_data

#                   ___
# остановился на создании примеров для обучения с учителем
#                   ___


filepath = 'stocks-and-etfs-market-data/Stocks/aa.us.txt'
df = txt_to_dataframe(filepath)
df = datetime_to_ms_and_set_index(df, "datetime")
df = all_candles_with_indicators(df)
df = normalize_using_pct_change(df)

# print(df)
# print('---')


# CREATING EXAMPLES FOR LEARNING WITH THE TEACHER (by anton + chatgpt)


# Определение функции create_dataset, которая принимает на вход DataFrame и параметр look_back.
# DataFrame - это основные данные, которые мы хотим использовать для обучения нашей модели.
# look_back - это количество предыдущих временных шагов, которые мы хотим использовать для прогнозирования следующего значения.
def create_dataset(df, look_back=1):
    dataX, dataY = [], [] # Инициализация двух пустых списков для хранения входных (X) и выходных (y) данных нашей модели.

    # Цикл по всему DataFrame, начиная с первого элемента и заканчивая предпоследним.
    for i in range(len(df)-look_back-1):
        a = df[i:(i+look_back)].values # Извлечение значений look_back для текущего временного шага.
        dataX.append(a) # Добавление извлеченных значений в список входных данных.
        dataY.append(df['close'].iloc[i + look_back]) # Добавление следующего значения 'close' в список выходных данных.

    # Возвращение списка входных и выходных данных в виде массивов NumPy.
    return np.array(dataX), np.array(dataY)

# Установка количества предыдущих значений, которые будут использоваться для прогнозирования следующего значения.
look_back = 3

# Создание наборов данных X и y, используя функцию create_dataset.
X, y = create_dataset(df, look_back)

# Разделение данных на обучающий и тестовый наборы.
# 67% данных используются для обучения, а остальные - для тестирования.
train_size = int(len(X) * 0.67)
test_size = len(X) - train_size
X_train, X_test = X[0:train_size,:], X[train_size:len(X),:]
y_train, y_test = y[0:train_size], y[train_size:len(y)]

# Сохранение каждого блока данных в отдельный файл.

# for i in range(len(X)):
#     np.save(f'X_block_{i}.npy', X[i])
#     np.save(f'y_block_{i}.npy', y[i])

print(y)
print(X)

# Вывод размеров обучающих и тестовых наборов данных.
# print('X_train shape: ', X_train.shape)
# print('y_train shape: ', y_train.shape)
# print('X_test shape: ', X_test.shape)
# print('y_test shape: ', y_test.shape)
# print("")
# print(X_train)
# print("")
# print("")
# print('y_train: ', y_train)
