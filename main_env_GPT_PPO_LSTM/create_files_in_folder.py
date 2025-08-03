import numpy as np
import os
import glob
import pandas as pd


def generate_dummy_csvs(output_folder, n_files=3):
    os.makedirs(output_folder, exist_ok=True)

    for i in range(n_files):
        length = np.random.randint(500, 2000)  # случайная длина
        # Начнём цену со 100.0; пусть растёт линейно + случайный шум
        price = 100.0
        rows = []
        for t in range(length):
            # Небольшой тренд + шум
            price += 1.0 + np.random.randn() * 0.1
            volume = np.random.randint(1, 1000)
            rows.append([t, price, volume])
        df = pd.DataFrame(rows, columns=['datetime', 'close', 'volume'])

        filename = f"dummy_file_{i+1}.csv"
        path = os.path.join(output_folder, filename)
        df.to_csv(path, index=False)

    print(f"Сгенерировано {n_files} CSV-файлов в папке: {output_folder}")


if __name__ == "__main__":
    # Пример использования:
    output_dir = "./dummy_data_folder"
    generate_dummy_csvs(output_dir, n_files=1000)





def reorder_csv_by_length(folder):
    # Находим все CSV-файлы
    csv_files = glob.glob(os.path.join(folder, "*.csv"))
    if not csv_files:
        print("В папке нет CSV-файлов.")
        return

    # Собираем (имя_файла, длина_dataframe)
    file_lengths = []
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        length = len(df)
        file_lengths.append((csv_file, length))

    # Сортируем по возрастанию длины
    file_lengths.sort(key=lambda x: x[1])

    # Переименовываем
    for i, (old_path, length) in enumerate(file_lengths, start=1):
        folder_name = os.path.dirname(old_path)
        new_filename = f"dummy_sorted_{i}.csv"  # Или другой шаблон, как нужно
        new_path = os.path.join(folder_name, new_filename)

        # Переименовываем (можно вместо os.rename скопировать, если нужно сохранить оригиналы)
        os.rename(old_path, new_path)
        print(f"{old_path} -> {new_path} (length={length})")

if __name__ == "__main__":
    folder_path = "./dummy_data_folder"
    reorder_csv_by_length(folder_path)