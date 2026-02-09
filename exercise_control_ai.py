import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import matplotlib.pyplot as plt
import kagglehub
import glob
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')


class PushupAnalyzerAI:
    def __init__(self):
        self.model = None
        self.is_trained = False
        self.labels = ['correct', 'incorrect']
        self.feature_names = []  # Для отладки

    def extract_pose_features(self, frame):
        """Извлечение признаков, фокусируясь на позе тела"""
        try:
            # Изменяем размер для единообразия
            frame = cv2.resize(frame, (320, 240))

            # Конвертируем в разные цветовые пространства
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            features = []

            # 1. Яркостные характеристики
            features.append(np.mean(gray))
            features.append(np.std(gray))
            features.append(np.median(gray))

            # 2. Цветовые характеристики (от кожи, одежды)
            # Кожа обычно имеет определенный диапазон в HSV
            lower_skin = np.array([0, 20, 70], dtype=np.uint8)
            upper_skin = np.array([20, 255, 255], dtype=np.uint8)
            skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
            features.append(np.mean(skin_mask) / 255)

            # 3. Текстура через градиенты
            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)

            features.append(np.mean(sobelx))
            features.append(np.mean(sobely))
            features.append(np.std(sobelx))
            features.append(np.std(sobely))

            # 4. Гистограмма ориентации градиентов
            magnitude, angle = cv2.cartToPolar(sobelx, sobely)
            hist, _ = np.histogram(angle, bins=8, range=(0, 2 * np.pi))
            hist = hist / hist.sum() if hist.sum() > 0 else hist
            features.extend(hist)

            # 5. Особенности контуров
            edges = cv2.Canny(gray, 50, 150)
            features.append(np.mean(edges) / 255)  # Плотность краев

            # Находим контуры
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                # Отношение площади к периметру
                area = cv2.contourArea(largest_contour)
                perimeter = cv2.arcLength(largest_contour, True)
                features.append(area / (perimeter + 1e-6))
            else:
                features.append(0)

            # 6. Симметрия (горизонтальная)
            left_half = gray[:, :gray.shape[1] // 2]
            right_half = gray[:, gray.shape[1] // 2:]
            if left_half.shape == right_half.shape:
                diff = np.abs(left_half - right_half)
                features.append(np.mean(diff))
            else:
                features.append(0)

            return np.array(features)

        except Exception as e:
            print(f"Ошибка извлечения признаков: {e}")
            return np.zeros(20)  # 20 признаков по умолчанию

    def process_video(self, video_path, max_frames=30):
        """Обработка видео с извлечением признаков из ключевых кадров"""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Не удалось открыть видео: {video_path}")
            return None

        features_per_frame = []
        frame_count = 0

        # Определяем общее количество кадров
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Выбираем ключевые кадры равномерно
        if total_frames > max_frames:
            frame_indices = np.linspace(0, total_frames - 1, max_frames, dtype=int)
        else:
            frame_indices = range(total_frames)

        for i in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if ret:
                features = self.extract_pose_features(frame)
                features_per_frame.append(features)
                frame_count += 1

        cap.release()

        if features_per_frame:
            # Статистики по всем кадрам
            features_array = np.array(features_per_frame)
            mean_features = np.mean(features_array, axis=0)
            std_features = np.std(features_array, axis=0)
            max_features = np.max(features_array, axis=0)
            min_features = np.min(features_array, axis=0)

            # Объединяем все статистики
            combined_features = np.concatenate([
                mean_features,
                std_features,
                max_features,
                min_features
            ])
            return combined_features

        return None

    def load_kaggle_dataset(self, dataset_path):
        """Загрузка датасета Kaggle с заданной структурой"""
        print("Загрузка датасета Kaggle...")

        # Проверяем структуру
        correct_path = os.path.join(dataset_path, "correct sequences")
        incorrect_path = os.path.join(dataset_path, "incorrect sequences")

        print(f"Путь к датасету: {dataset_path}")
        print(f"Путь к правильным: {correct_path}")
        print(f"Путь к неправильным: {incorrect_path}")

        # Проверяем существование директорий
        if not os.path.exists(correct_path):
            print(f"Директория 'correct sequences' не найдена!")
            # Пробуем найти с другим именем
            for item in os.listdir(dataset_path):
                if 'correct' in item.lower():
                    correct_path = os.path.join(dataset_path, item)
                    print(f"Найдена альтернативная директория: {correct_path}")
                    break

        if not os.path.exists(incorrect_path):
            print(f"Директория 'incorrect sequences' не найдена!")
            for item in os.listdir(dataset_path):
                if 'incorrect' in item.lower():
                    incorrect_path = os.path.join(dataset_path, item)
                    print(f"Найдена альтернативная директория: {incorrect_path}")
                    break

        video_data = []

        # Обрабатываем правильные отжимания
        if os.path.exists(correct_path):
            print(f"\nОбработка правильных отжиманий...")
            video_files = glob.glob(os.path.join(correct_path, "*.mp4")) + \
                          glob.glob(os.path.join(correct_path, "*.avi")) + \
                          glob.glob(os.path.join(correct_path, "*.mov"))

            print(f"Найдено {len(video_files)} видеофайлов")

            for video_file in tqdm(video_files[:50], desc="Correct videos"):  # Ограничим для скорости
                features = self.process_video(video_file)
                if features is not None:
                    video_data.append({
                        'path': video_file,
                        'features': features,
                        'label': 0  # 0 = correct
                    })

        # Обрабатываем неправильные отжимания
        if os.path.exists(incorrect_path):
            print(f"\nОбработка неправильных отжиманий...")
            video_files = glob.glob(os.path.join(incorrect_path, "*.mp4")) + \
                          glob.glob(os.path.join(incorrect_path, "*.avi")) + \
                          glob.glob(os.path.join(incorrect_path, "*.mov"))

            print(f"Найдено {len(video_files)} видеофайлов")

            for video_file in tqdm(video_files[:50], desc="Incorrect videos"):  # Ограничим для скорости
                features = self.process_video(video_file)
                if features is not None:
                    video_data.append({
                        'path': video_file,
                        'features': features,
                        'label': 1  # 1 = incorrect
                    })

        print(f"\nВсего обработано {len(video_data)} видео")
        correct_count = len([v for v in video_data if v['label'] == 0])
        incorrect_count = len([v for v in video_data if v['label'] == 1])
        print(f"  Правильные: {correct_count}")
        print(f"  Неправильные: {incorrect_count}")

        return video_data

    def train_model(self, video_data, test_size=0.2):
        """Обучение модели на извлеченных признаках"""
        if len(video_data) < 20:
            print(f"Недостаточно данных! Нужно минимум 20 видео, а есть {len(video_data)}")
            return False

        # Подготовка данных
        X = np.array([v['features'] for v in video_data])
        y = np.array([v['label'] for v in video_data])

        print(f"\nРазмерность признаков: {X.shape}")
        print(f"Размерность меток: {y.shape}")

        # Проверяем, что у нас есть оба класса
        unique_classes = np.unique(y)
        print(f"Найдено классов: {len(unique_classes)}")
        print(f"Уникальные классы: {unique_classes}")

        if len(unique_classes) < 2:
            print("ОШИБКА: В данных представлен только один класс!")
            print("Для обучения бинарной классификации нужны оба класса (правильные и неправильные).")
            print("Проверьте, что в датасете есть видео обоих типов.")
            return False

        # Разделение на train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        print(f"Тренировочные данные: {X_train.shape[0]} samples")
        print(f"Тестовые данные: {X_test.shape[0]} samples")

        # Обучение модели
        print("\nОбучение модели Random Forest...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1  # Используем все ядра
        )

        self.model.fit(X_train, y_train)

        # Оценка модели
        train_score = self.model.score(X_train, y_train)
        test_score = self.model.score(X_test, y_test)

        print(f"\nРезультаты обучения:")
        print(f"  Точность на тренировочных данных: {train_score:.3f}")
        print(f"  Точность на тестовых данных: {test_score:.3f}")

        # Детальная оценка - проверяем какие классы есть в тестовых данных
        unique_test_classes = np.unique(y_test)
        if len(unique_test_classes) == 2:
            # Оба класса присутствуют
            y_pred = self.model.predict(X_test)
            print("\nОтчет классификации:")
            print(classification_report(y_test, y_pred, target_names=self.labels))

            # Матрица ошибок
            cm = confusion_matrix(y_test, y_pred)
            print("Матрица ошибок:")
            print(cm)
        elif len(unique_test_classes) == 1:
            # Только один класс в тестовых данных
            print(f"\nВнимание: В тестовых данных только один класс ({self.labels[unique_test_classes[0]]})")
            print("Отчет классификации недоступен - нужны оба класса для оценки.")
        else:
            print("Неизвестная ошибка с классами")

        self.is_trained = True

        # Сохранение модели
        joblib.dump(self.model, 'pushup_analyzer_model.pkl')
        print("\nМодель сохранена в 'pushup_analyzer_model.pkl'")

        return True

    def save_model(self, path='pushup_analyzer_model.pkl'):
        """Сохранение модели"""
        if self.is_trained:
            joblib.dump(self.model, path)
            print(f"Модель сохранена в {path}")
            return True
        return False

    def load_model(self, path='pushup_analyzer_model.pkl'):
        """Загрузка модели"""
        if os.path.exists(path):
            self.model = joblib.load(path)
            self.is_trained = True
            print(f"Модель загружена из {path}")
            return True
        else:
            print(f"Файл модели {path} не найден")
            return False

    def analyze_video(self, video_path):
        """Анализ видео на правильность отжиманий"""
        if not self.is_trained:
            print("Модель не обучена!")
            return None

        features = self.process_video(video_path)
        if features is None:
            print("Не удалось обработать видео")
            return None

        prediction = self.model.predict([features])[0]
        probabilities = self.model.predict_proba([features])[0]

        result = {
            'prediction': self.labels[prediction],
            'confidence': float(probabilities[prediction]),
            'probabilities': {
                'correct': float(probabilities[0]),
                'incorrect': float(probabilities[1])
            }
        }

        print(f"Результат анализа: {result['prediction']}")
        print(f"Уверенность: {result['confidence']:.3f}")
        print(f"Вероятности: Правильные - {result['probabilities']['correct']:.3f}, "
              f"Неправильные - {result['probabilities']['incorrect']:.3f}")

        return result

    def analyze_frame(self, frame):
        """Анализ одного кадра"""
        if not self.is_trained:
            return "Модель не обучена"

        try:
            features = self.extract_pose_features(frame)
            if len(features.shape) == 1:
                features = features.reshape(1, -1)

            prediction = self.model.predict(features)[0]
            confidence = np.max(self.model.predict_proba(features)[0])

            return f"{self.labels[prediction]} ({confidence:.2f})"
        except Exception as e:
            return f"Ошибка: {str(e)}"


def main():
    """Основная функция для обучения и тестирования"""
    print("=== Система анализа правильности отжиманий ===\n")

    # Создаем экземпляр AI
    ai = PushupAnalyzerAI()

    while True:
        # Опции
        print("\nВыберите действие:")
        print("1. Скачать и обучить модель на датасете Kaggle")
        print("2. Загрузить существующую модель")
        print("3. Протестировать на конкретном видео")
        print("4. Выход")

        choice = input("\nВаш выбор (1-4): ")

        if choice == "1":
            # Скачиваем датасет
            print("\nСкачивание датасета Kaggle...")
            try:
                path = kagglehub.dataset_download("mohamadashrafsalama/pushup")
                print(f"Датасет скачан в: {path}")

                # Загружаем данные
                video_data = ai.load_kaggle_dataset(path)

                if len(video_data) > 0:
                    # Обучаем модель
                    ai.train_model(video_data)
                else:
                    print("Не удалось загрузить данные!")

            except Exception as e:
                print(f"Ошибка при работе с Kaggle: {e}")
                print("Убедитесь, что у вас установлен kagglehub и есть доступ к Kaggle")

        elif choice == "2":
            # Загружаем модель
            model_path = 'pushup_analyzer_model.pkl'  # Фиксированный путь для Kaggle

            if ai.load_model(model_path):
                print("Модель успешно загружена!")

        elif choice == "3":
            # Тестируем на видео
            print("Тестирование модели...")

            # Проверяем, есть ли модель
            if not ai.is_trained:
                print("Модель не обучена! Попробуйте сначала загрузить модель.")
                continue

            # Ищем видео в датасете для тестирования
            try:
                # Пробуем найти датасет
                dataset_path = "/kaggle/input/pushup"  # Стандартный путь в Kaggle
                if os.path.exists(dataset_path):
                    # Ищем видеофайлы
                    video_files = []
                    for root, dirs, files in os.walk(dataset_path):
                        for file in files:
                            if file.lower().endswith(('.mp4', '.avi', '.mov')):
                                video_files.append(os.path.join(root, file))

                    if video_files:
                        # Берем первое найденное видео
                        test_video = video_files[0]
                        print(f"Тестируем на видео: {test_video}")
                        result = ai.analyze_video(test_video)

                        if result:
                            print(f"\nФинальный результат: {result['prediction']}")
                            if result['confidence'] > 0.7:
                                print("✅ Высокая уверенность в результате")
                            elif result['confidence'] > 0.5:
                                print("⚠️  Средняя уверенность в результате")
                            else:
                                print("❌ Низкая уверенность в результате")
                    else:
                        print("Видеофайлы не найдены в датасете!")
                else:
                    print("Датасет не найден!")

            except Exception as e:
                print(f"Ошибка при тестировании: {e}")

        elif choice == "4":
            print("Выход...")
            break

        else:
            print("Неверный выбор!")

    print("\nГотово!")


if __name__ == "__main__":
    main()