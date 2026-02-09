import warnings
import tensorflow
import cv2
import mediapipe as mp
import numpy as np
import os
try:
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    warnings.filterwarnings('ignore', category=UserWarning, module='tensorflow')
except ImportError:
    pass
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Папки для сохранения данных
DATA_PATH = os.path.join('MP_Data')
# Названия упражнений (классы)
ACTIONS = ['pushups', 'squats', 'pullups']
# Количество видео/последовательностей для сбора
no_sequences = 30
# Количество кадров в одной последовательности
sequence_length = 30

# Создание структуры папок
for action in ACTIONS:
    for sequence in range(no_sequences):
        try:
            os.makedirs(os.path.join(DATA_PATH, action, str(sequence)))
        except:
            pass

cap = cv2.VideoCapture(0)  # Использует веб-камеру (0)

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    for action in ACTIONS:
        for sequence in range(no_sequences):
            for frame_num in range(sequence_length):
                ret, frame = cap.read()
                if not ret:
                    break

                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image.flags.writeable = False
                results = pose.process(image)
                image.flags.writeable = True
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

                if results.pose_landmarks:
                    mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

                    # Извлечение координат и сохранение в numpy файл
                    landmarks = np.array(
                        [[lm.x, lm.y, lm.z, lm.visibility] for lm in results.pose_landmarks.landmark]).flatten()
                    npy_path = os.path.join(DATA_PATH, action, str(sequence), str(frame_num))
                    np.save(npy_path, landmarks)

                cv2.putText(image, f'Collecting Frames for {action} Sequence Number {sequence}', (15, 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                cv2.imshow('OpenCV Feed', image)

                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break

            # Небольшая пауза между записями последовательностей
            if sequence < no_sequences - 1:
                cv2.waitKey(2000)  # Подождите 2 секунды перед началом новой записи

    cap.release()
    cv2.destroyAllWindows()
