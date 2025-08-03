# import numpy as np
# import pandas as pd
#
# class TradingEnv:
#     def __init__(self, df, balance=1000):
#         self.df = df
#         self.normalization_method = "log_return"
#         self.df_scaled = self.normalization(self.df, self.normalization_method)
#
#     def normalize_log_return(self, df):
#         df = df.copy()  # Создаем копию данных
#         cols_to_normalize = df.columns.difference(['datetime'])
#
#         # Исправление индексации для замены значений
#         df.loc[(df[cols_to_normalize] <= 0).all(axis=1), cols_to_normalize] = 1e-9
#
#         missing_cols = [col for col in cols_to_normalize if col not in df.columns]
#         if missing_cols:
#             print("Missing columns:", missing_cols)
#
#         df[cols_to_normalize] = np.log(df[cols_to_normalize] / df[cols_to_normalize].shift(1))
#         df.drop(df.index[:1], inplace=True)  # Удаление только первой строки
#
#         df.replace([np.inf, -np.inf], np.nan, inplace=True)
#         df.fillna(0.0, inplace=True)
#         df.interpolate(inplace=True)
#         return df
#
#
#     def normalization(self, df, method):
#         cols_to_normalize = df.columns.difference(['datetime'])
#
#         if method == "log_return":
#             with np.errstate(divide='ignore', invalid='ignore'):
#                 df[cols_to_normalize] = self.normalize_log_return(df[cols_to_normalize])
#
#         # elif method == "mean_std":
#         #     self.rolling_standardize(df[cols_to_normalize])
#         #     df.drop(df.index[:self.n], inplace=True)  # Удаление только первых n строк
#         else:
#             raise ValueError(f"Invalid normalization method: {method}")
#         return df
#
#
# df = pd.read_csv('/Users/olbozh/Ai_database/ABSOLUT(with indicators)_stocks-and-etfs-market-data/ABSOLUT(with indicators)_stocks/aaba.us_norm.csv')
# env = TradingEnv(df)
#
# df_scaled = env.normalization(df, "log_return")
# df_scaled.to_csv('norm.csv', index=True)



import pandas as pd
import numpy as np

# Загрузка данных
df_original = pd.read_csv("/Users/olbozh/Ai_database/ABSOLUT(with indicators)_stocks-and-etfs-market-data/ABSOLUT(with indicators)_stocks/aaba.us_norm.csv")

# Выбор столбцов для нормализации (все столбцы, кроме 'datetime')
cols_to_normalize = df_original.columns[1:]

# Нормализация данных с использованием логарифмической разницы
df_normalized = df_original.copy()
df_normalized[cols_to_normalize] = np.log(df_normalized[cols_to_normalize] / df_normalized[cols_to_normalize].shift(1))

# Удаление первой строки, так как она содержит NaN из-за операции shift
df_normalized.drop(df_normalized.index[:1], inplace=True)

# Замена бесконечных значений на NaN и интерполяция пропущенных значений
df_normalized.replace([np.inf, -np.inf], np.nan, inplace=True)
df_normalized.fillna(0.0, inplace=True)
df_normalized.interpolate(inplace=True)

# Сохранение нормализованных данных, если необходимо
df_normalized.to_csv("normalized_data.csv", index=False)
