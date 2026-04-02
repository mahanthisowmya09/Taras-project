import cv2
import numpy as np

def cartoonify(img, num_colors=9):
    # Resize for speed
    img_small = cv2.resize(img, (640, 480))

    # 1. Bilateral filter for smooth color
    color = cv2.bilateralFilter(img_small, d=9, sigmaColor=250, sigmaSpace=250)

    # 2. Color quantization using KMeans
    data = np.float32(color).reshape((-1, 3))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.001)
    _, labels, centers = cv2.kmeans(data, num_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    quantized = centers[labels.flatten()].reshape(color.shape).astype(np.uint8)

    # 3. Edge detection
    gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)
    blur = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        blockSize=9,
        C=2
    )

    # 4. Combine color and edge
    edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    cartoon = cv2.bitwise_and(quantized, edges_colored)

    return cartoon

# Webcam capture
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(cv2.flip(frame, 1), (640, 480))
    cartoon = cartoonify(frame)

    # Stack original and cartoon horizontally
    combined = np.hstack((frame, cartoon))

    # Show the combined image
    cv2.imshow("Original + Cartoon", combined)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
