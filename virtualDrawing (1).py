import cv2
import numpy as np
import mediapipe as mp

# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# Initial settings
draw_color = (0, 0, 255)  # Default: red
brush_thickness = 5
eraser_thickness = 50
xp, yp = 0, 0

cap = cv2.VideoCapture(0)
canvas = None

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros_like(frame)

    # Hand landmark detection
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            lm_list = handLms.landmark
            x1 = int(lm_list[8].x * w)  # Index fingertip
            y1 = int(lm_list[8].y * h)
            x2 = int(lm_list[12].x * w)  # Middle fingertip
            y2 = int(lm_list[12].y * h)

            # Detect finger up/down
            index_up = lm_list[8].y < lm_list[6].y
            middle_up = lm_list[12].y < lm_list[10].y

            # Drawing Mode (Only index finger up)
            if index_up and not middle_up:
                cv2.circle(frame, (x1, y1), 10, draw_color, cv2.FILLED)

                if xp == 0 and yp == 0:
                    xp, yp = x1, y1

                thickness = eraser_thickness if draw_color == (0, 0, 0) else brush_thickness
                cv2.line(canvas, (xp, yp), (x1, y1), draw_color, thickness)
                xp, yp = x1, y1

            else:
                xp, yp = 0, 0  # Reset when not drawing

            # Draw landmarks
            mp_draw.draw_landmarks(frame, handLms, mp_hands.HAND_CONNECTIONS)

            # Color/eraser/clear selection
            if y1 < 60:
                if 10 < x1 < 60:
                    draw_color = (0, 0, 255)  # Red
                elif 70 < x1 < 120:
                    draw_color = (0, 255, 0)  # Green
                elif 130 < x1 < 180:
                    draw_color = (255, 0, 0)  # Blue
                elif 190 < x1 < 240:
                    draw_color = (0, 0, 0)    # Eraser
                elif 250 < x1 < 320:
                    canvas = np.zeros_like(frame)  # Clear screen

    # Merge canvas and webcam frame
    gray_canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, inv_canvas = cv2.threshold(gray_canvas, 50, 255, cv2.THRESH_BINARY_INV)
    inv_canvas = cv2.cvtColor(inv_canvas, cv2.COLOR_GRAY2BGR)
    frame = cv2.bitwise_and(frame, inv_canvas)
    frame = cv2.bitwise_or(frame, canvas)

    # Draw toolbar buttons
    cv2.rectangle(frame, (10, 10), (60, 60), (0, 0, 255), -1)
    cv2.putText(frame, 'R', (25, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.rectangle(frame, (70, 10), (120, 60), (0, 255, 0), -1)
    cv2.putText(frame, 'G', (85, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.rectangle(frame, (130, 10), (180, 60), (255, 0, 0), -1)
    cv2.putText(frame, 'B', (145, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.rectangle(frame, (190, 10), (240, 60), (0, 0, 0), -1)
    cv2.putText(frame, 'Er', (205, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.rectangle(frame, (250, 10), (320, 60), (0, 255, 255), -1)
    cv2.putText(frame, 'CLR', (255, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    # Show the frame
    cv2.imshow("Virtual Paint", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
