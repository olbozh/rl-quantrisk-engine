import glob
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.data import Dataset

# Загрузка модели
model = load_model('model_test.h5')

# Создание датасета
def create_dataset(data, window_size, horizon):
    def generator():
        for i in range(len(data) - window_size - horizon + 1):
            x = data[i:i+window_size]
            y = data[i+window_size:i+window_size+horizon]
            yield x, y

    return Dataset.from_generator(generator, output_signature=(
        tf.TensorSpec(shape=(window_size, data.shape[-1]), dtype=tf.float32),
        tf.TensorSpec(shape=(horizon, data.shape[-1]), dtype=tf.float32)
    ))

# Чтение каждого файла из каталога
file_paths = glob.glob("/Users/olbozh/Ai_database/NORM(log_returns)_stocks-and-etfs-market-data/NORM_ETFs(log_return)/*.csv")  # Укажите путь к вашим тестовым файлам
window_size = 120
horizon = 120
losses = []

for file_path in file_paths:
    test_df = pd.read_csv(file_path)
    test_df.set_index('datetime', drop=True, inplace=True)

    test_dataset = create_dataset(test_df.values, window_size, horizon)
    test_dataset = test_dataset.batch(16)

    # Оценка модели на новых данных
    loss = model.evaluate(test_dataset, verbose=0)  # verbose=0 предотвращает вывод прогресса
    print(f'Loss for {file_path}: {loss}')
    losses.append(loss)

# Вычисляем и выводим среднюю ошибку по всем файлам
average_loss = sum(losses) / len(losses)
print('Average loss:', average_loss)
