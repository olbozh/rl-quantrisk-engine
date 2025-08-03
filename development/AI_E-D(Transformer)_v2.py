import glob
import pandas as pd
import tensorflow as tf
import keras


from tensorflow.data import Dataset
from keras.models import Model
from keras.layers import Input, Dense, MultiHeadAttention, LayerNormalization
from keras.losses import MeanSquaredError
from keras.layers import LeakyReLU

print(tf.__version__)
print(keras.__version__)
a=tf.config.list_physical_devices()
print(a)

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

def create_encoder(d_model, num_heads, num_layers, dim_feedforward):
    inputs = Input(shape=(None, d_model))

    x = inputs
    for _ in range(num_layers):
        attn_output = MultiHeadAttention(num_heads=num_heads, key_dim=d_model)(x, x)
        x = LayerNormalization(epsilon=1e-6)(x + attn_output)
        ff_output = Dense(dim_feedforward, activation=LeakyReLU(alpha=0.01))(x)
        ff_output = Dense(d_model)(ff_output)
        x = LayerNormalization(epsilon=1e-6)(x + ff_output)

    return Model(inputs=inputs, outputs=x)

def create_decoder(d_model, num_heads, num_layers, dim_feedforward):
    inputs = Input(shape=(None, d_model))
    encoded_inputs = Input(shape=(None, d_model))

    x = inputs
    for _ in range(num_layers):
        attn_output = MultiHeadAttention(num_heads=num_heads, key_dim=d_model)(x, encoded_inputs)
        x = LayerNormalization(epsilon=1e-6)(x + attn_output)
        ff_output = Dense(dim_feedforward, activation=LeakyReLU(alpha=0.01))(x)
        ff_output = Dense(d_model)(ff_output)
        x = LayerNormalization(epsilon=1e-6)(x + ff_output)

    outputs = Dense(d_model)(x)

    return Model(inputs=[inputs, encoded_inputs], outputs=outputs)

def create_model(d_model, num_heads, num_layers, dim_feedforward):
    inputs = Input(shape=(None, d_model))

    encoder = create_encoder(d_model, num_heads, num_layers, dim_feedforward)
    decoder = create_decoder(d_model, num_heads, num_layers, dim_feedforward)

    encoded = encoder(inputs)
    outputs = decoder([inputs, encoded])

    return Model(inputs=inputs, outputs=outputs)

def read_and_process_files(file_paths):
    dataframes = {}
    for file_path in file_paths:
        df = pd.read_csv(file_path)
        key = file_path.split('/')[-1]
        dataframes[key] = df
    return dataframes

def train_on_dataframes(dataframes, model, callbacks, window_size, horizon, batch_size, num_epochs):
    total_files = len(dataframes)
    processed_files = 0

    for file_name, df in dataframes.items():
        df.set_index('datetime', drop=True, inplace=True)
        n = len(df)
        if n < window_size + horizon + 1:
            print(f"Skipping {file_name} due to insufficient data")
            continue

        train_df = df[:int(n * 0.8)]
        val_df = df[int(n * 0.8):]

        if len(train_df) < window_size + horizon + 1 or len(val_df) < window_size + horizon + 1:
            print(f"Skipping {file_name} due to insufficient data for training/validation")
            continue

        print(f"Training model on {file_name}")
        train_dataset = create_dataset(train_df.values, window_size, horizon)
        train_dataset = train_dataset.batch(batch_size)
        val_dataset = create_dataset(val_df.values, window_size, horizon)
        val_dataset = val_dataset.batch(batch_size)

        try:
            model.fit(train_dataset, epochs=num_epochs, validation_data=val_dataset, callbacks=callbacks)
        except tf.errors.InvalidArgumentError:
            print(f"Skipping {file_name} due to NaN or Inf in loss during training")
            continue

        processed_files += 1
        print(f"Processed files: {processed_files} out of {total_files} ({processed_files / total_files * 100}%)")

def create_callbacks(name_file_for_save):
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3)
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        name_file_for_save, monitor='val_loss', verbose=1,
        save_best_only=True, save_weights_only=False,
        mode='auto', save_freq='epoch'
    )
    return [early_stopping, checkpoint]

# Define hyperparameters
window_size = 120
horizon = 120
batch_size = 32
d_model = 54
num_heads = 6
num_layers = 2
dim_feedforward = 2048
num_epochs = 100
learning_rate = 0.0001
name_file_for_save = "model_test.h5"

# Create the model
model = create_model(d_model, num_heads, num_layers, dim_feedforward)
optimizer = tf.keras.optimizers.legacy.Adam(learning_rate, clipvalue=1.0)
model.compile(loss=MeanSquaredError(), optimizer=optimizer)

# Create callbacks
callbacks = create_callbacks(name_file_for_save)

# Read and process files
file_paths = glob.glob("/Users/olbozh/Ai_database/NORM(log_returns)_stocks-and-etfs-market-data/NORM_stocks(log_return)/*.csv")
dataframes = read_and_process_files(file_paths)

# Train the model
train_on_dataframes(dataframes, model, callbacks, window_size, horizon, batch_size, num_epochs)

# Save the best model
model.save(name_file_for_save)


# Processed files: 1853 out of 7162 (25.87266126780229%)
# Process finished with exit code 137 (interrupted by signal 9: SIGKILL)
