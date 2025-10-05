import cv2
from cvzone.HandTrackingModule import HandDetector
import os
import numpy as np
import math
import time

# Create folder if it doesn't exist
folder = "Data/peace"
if not os.path.exists(folder):
    os.makedirs(folder)

# Initialize webcam and hand detector
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)
offset = 20
imgSize = 300
counter = 0

while True:
    success, img = cap.read()
    if not success:
        continue

    imgOutput = img.copy()
    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        # Create white canvas
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
        hImg, wImg, _ = img.shape

        # Ensure crop is within image boundaries
        x1 = max(0, x - offset)
        y1 = max(0, y - offset)
        x2 = min(wImg, x + w + offset)
        y2 = min(hImg, y + h + offset)

        imgCrop = img[y1:y2, x1:x2]

        # Skip if crop is empty
        if imgCrop.size == 0:
            continue

        aspectRatio = h / w

        if aspectRatio > 1:
            k = imgSize / h
            wCal = math.ceil(k * w)
            imgResize = cv2.resize(imgCrop, (wCal, imgSize))
            wGap = math.ceil((imgSize - wCal) / 2)
            imgWhite[:, wGap:wCal + wGap] = imgResize
        else:
            k = imgSize / w
            hCal = math.ceil(k * h)
            imgResize = cv2.resize(imgCrop, (imgSize, hCal))
            hGap = math.ceil((imgSize - hCal) / 2)
            imgWhite[hGap:hCal + hGap, :] = imgResize

        # Show cropped and processed images
        cv2.imshow("ImageCrop", imgCrop)
        cv2.imshow("ImageWhite", imgWhite)

    cv2.imshow("Image", imgOutput)

    key = cv2.waitKey(1)

    # Save image when 's' is pressed
    if key == ord("s"):
        counter += 1
        cv2.imwrite(os.path.join(folder, f'{time.time()}.jpg'), imgWhite)
        print(counter)

    # Quit when 'q' is pressed
    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
