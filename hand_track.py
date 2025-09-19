import cv2
import numpy as np
import mediapipe as mp
import time

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=2,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.5)

# Start video capture
cap = cv2.VideoCapture(0)

# ---- Filter functions ----
def filter_bw(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

def filter_invert(frame):
    return cv2.bitwise_not(frame)

def filter_thermal(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)

def filter_depth(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_BONE)

def filter_sepia(frame):
    kernel = np.array([[0.272, 0.534, 0.131],
                       [0.349, 0.686, 0.168],
                       [0.393, 0.769, 0.189]])
    sepia = cv2.transform(frame, kernel)
    sepia = np.clip(sepia, 0, 255)
    return sepia.astype(np.uint8)

def filter_sketch(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    inv = cv2.bitwise_not(gray)
    blur = cv2.GaussianBlur(inv, (21, 21), 0)
    sketch = cv2.divide(gray, 255 - blur, scale=256)
    return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)

def filter_cartoon(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 7)
    edges = cv2.adaptiveThreshold(gray, 255,
                                  cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, 9, 9)
    color = cv2.bilateralFilter(frame, 9, 300, 300)
    cartoon = cv2.bitwise_and(color, color, mask=edges)
    return cartoon

def filter_blur(frame):
    return cv2.GaussianBlur(frame, (25, 25), 0)

def filter_emboss(frame):
    kernel = np.array([[ -2, -1, 0],
                       [ -1,  1, 1],
                       [  0,  1, 2]])
    emboss = cv2.filter2D(frame, -1, kernel) + 128
    return emboss

# ---- Filter list ----
filters = [
    filter_bw,
    filter_invert,
    filter_thermal,
    filter_depth,
    filter_sepia,
    filter_sketch,
    filter_cartoon,
    filter_blur,
    filter_emboss
]

filter_names = [
    'Black & White',
    'Invert',
    'Thermal',
    'Depth',
    'Sepia',
    'Sketch',
    'Cartoon',
    'Blur',
    'Emboss'
]

current_filter = 0
pinch_threshold = 30  # pixels
last_pinch_time = 0
pinch_cooldown = 1.0  # seconds

# ---- Main loop ----
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        left_hand_points = []
        right_hand_points = []
        pinch_detected = False

        if results.multi_hand_landmarks and len(results.multi_hand_landmarks) == 2:
            for hand_landmarks, hand_info in zip(results.multi_hand_landmarks, results.multi_handedness):
                label = hand_info.classification[0].label
                thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
                index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
                x_thumb, y_thumb = int(thumb_tip.x * w), int(thumb_tip.y * h)
                x_index, y_index = int(index_tip.x * w), int(index_tip.y * h)

                # Pinch detection
                pinch_dist = np.hypot(x_thumb - x_index, y_thumb - y_index)
                if pinch_dist < pinch_threshold:
                    pinch_detected = True

                if label == 'Left':
                    left_hand_points = [(x_thumb, y_thumb), (x_index, y_index)]
                elif label == 'Right':
                    right_hand_points = [(x_thumb, y_thumb), (x_index, y_index)]

                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            if left_hand_points and right_hand_points:
                # ROI polygon
                roi_points = left_hand_points + right_hand_points
                left_thumb, left_index, right_thumb, right_index = roi_points
                rect_points = [left_index, right_index, right_thumb, left_thumb]
                pts = np.array(rect_points, np.int32)

                cv2.polylines(frame, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

                mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(mask, [pts], 255)

                # Apply current filter
                filtered = filters[current_filter](frame)
                mask3 = cv2.merge([mask, mask, mask]) // 255
                output = filtered * mask3 + frame * (1 - mask3)
                output = output.astype(np.uint8)

                # Show filter name
                cv2.putText(output, filter_names[current_filter], (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.imshow('Hand Gesture Filter', output)

                # Change filter if pinch detected
                if pinch_detected and (time.time() - last_pinch_time) > pinch_cooldown:
                    current_filter = (current_filter + 1) % len(filters)
                    last_pinch_time = time.time()
            else:
                cv2.imshow('Hand Gesture Filter', frame)
        else:
            cv2.imshow('Hand Gesture Filter', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    hands.close()
