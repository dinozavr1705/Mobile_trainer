import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import os
import glob  # Добавляем библиотеку для поиска файлов

DATA_PATH = os.path.join('MP_Data')
ACTIONS = ['pushups', 'squats', 'pullups']
no_sequences = 30
sequence_length = 30

# 1. Загрузка и подготовка данных
label_encoder = LabelEncoder()
labels = label_encoder.fit_transform(ACTIONS)

X_data, y_data = [], []
total_loaded_samples = 0

for action in ACTIONS:
    for sequence in range(no_sequences):
        window = []
        # Используем glob для проверки наличия всех файлов
        sequence_path = os.path.join(DATA_PATH, action, str(sequence))
        files = glob.glob(os.path.join(sequence_path, "*.npy"))

        if len(files) == sequence_length:
            for frame_num in range(sequence_length):
                npy_path = os.path.join(sequence_path, f'{frame_num}.npy')
                landmarks = np.load(npy_path)
                window.append(landmarks)

            # Усредняем ключевые точки по всем кадрам
            averaged_landmarks = np.mean(window, axis=0)
            X_data.append(averaged_landmarks)

            label_index = label_encoder.transform([action])
            y_data.append(label_index)
            total_loaded_samples += 1
        else:
            print(f"Пропущена последовательность: {sequence_path} (Найдено {len(files)} из {sequence_length} кадров)")

X = np.array(X_data)
y = np.array(y_data).flatten()  # Убираем лишнее измерение у меток

print(f"\nВсего загружено примеров для обучения: {total_loaded_samples}")
print(f"Размер X: {X.shape}")
print(f"Размер y: {y.shape}")

# Если данных нет, прерываем выполнение и выводим ошибку
if total_loaded_samples == 0:
    print("\n\nКРИТИЧЕСКАЯ ОШИБКА: Нет загруженных данных (n_samples=0).")
    print("Убедитесь, что вы запустили Шаг 1 (Сбор данных) и файлы .npy существуют в папке MP_Data.")
else:
    # 2. Разделение данных на обучающую и тестовую выборки
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Построение и обучение модели RandomForestClassifier
    print("\nНачинаю обучение модели RandomForest...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("Обучение завершено.")

    # 4. Оценка модели
    y_pred = model.predict(X_test)
    print("\n--- Отчет по оценке модели ---")
    print(f"Точность (Accuracy): {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=ACTIONS))

    # 5. Сохранение модели
    with open('exercise_rf_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    print("Модель успешно сохранена как exercise_rf_model.pkl")

