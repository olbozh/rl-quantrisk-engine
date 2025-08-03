import tensorflow as tf
import pandas as pd
import glob
import keras
print(tf.__version__)
print(keras.__version__)
a=tf.config.list_physical_devices()
print(a)
from tensorflow.data import Dataset
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.layers import MultiHeadAttention, LayerNormalization
from tensorflow.keras.losses import MeanSquaredError
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.layers import LeakyReLU



# Чтение каждого файла из каталога
file_paths = glob.glob("/Users/olbozh/Ai_database/NORM(log_returns)_stocks-and-etfs-market-data/NORM_stocks(log_return)/*.csv")

# Подготовка словаря, где ключом будет имя файла, а значением - соответствующий DataFrame
dataframes = {}
for file_path in file_paths:
    df = pd.read_csv(file_path)
    key = file_path.split('/')[-1]  # Убираем путь до файла, оставляем только его имя
    dataframes[key] = df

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

# Создание модели трансформера
def create_model(d_model, num_heads, num_layers, dim_feedforward):
    inputs = Input(shape=(None, d_model))

    x = inputs
    for _ in range(num_layers):
        # Многослойное внимание
        attn_output = MultiHeadAttention(num_heads=num_heads, key_dim=d_model)(x, x)
        # Add & Norm
        x = LayerNormalization(epsilon=1e-6)(x + attn_output)
        # Позиционно-зависимый слой
        ff_output = Dense(dim_feedforward, activation=LeakyReLU(alpha=0.01))(x) # replace ReLU with LeakyReLU
        ff_output = Dense(d_model)(ff_output)
        # Add & Norm
        x = LayerNormalization(epsilon=1e-6)(x + ff_output)

    outputs = Dense(d_model)(x)

    return Model(inputs=inputs, outputs=outputs)

# Гиперпараметры
window_size = 120
horizon = 120
batch_size = 32
d_model = 54
num_heads = 6
num_layers = 2
dim_feedforward = 2048
num_epochs = 100
learning_rate = 0.0001  # decrease learning rate
name_file_for_save = "model_test.h5"

model = create_model(d_model, num_heads, num_layers, dim_feedforward)
optimizer = tf.keras.optimizers.legacy.Adam(learning_rate, clipvalue=1.0)  # use legacy Adam and add gradient clipping
model.compile(loss=MeanSquaredError(), optimizer=optimizer)


# Создание колбеков
early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3)
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    name_file_for_save, monitor='val_loss', verbose=1,
    save_best_only=True, save_weights_only=False,
    mode='auto', save_freq='epoch'
)

# Обучение модели для каждого актива
for file_name, df in dataframes.items():
    df.set_index('datetime', drop=True, inplace=True)
    n = len(df)
    if n < window_size + horizon + 1:
        print(f"Skipping {file_name} due to insufficient data")
        continue

    train_df = df[:int(n * 0.8)]
    val_df = df[int(n * 0.8):]

    # Проверка на достаточность данных для обучающего и валидационного наборов
    if len(train_df) < window_size + horizon + 1 or len(val_df) < window_size + horizon + 1:
        print(f"Skipping {file_name} due to insufficient data for training/validation")
        continue

    print(f"Training model on {file_name}")
    train_dataset = create_dataset(train_df.values, window_size, horizon)
    train_dataset = train_dataset.batch(batch_size)
    val_dataset = create_dataset(val_df.values, window_size, horizon)
    val_dataset = val_dataset.batch(batch_size)

    # Обучение модели
    try:
        model.fit(train_dataset, epochs=num_epochs, validation_data=val_dataset, callbacks=[early_stopping, checkpoint])
    except tf.errors.InvalidArgumentError:
        print(f"Skipping {file_name} due to NaN or Inf in loss during training")
        continue

# Загрузка лучшей модели
model.save(name_file_for_save)