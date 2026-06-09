import cv2
import pyttsx3
import time
import numpy as np
import winsound

# voice engine
engine = pyttsx3.init()

# camera start
cap = cv2.VideoCapture(0)

prev_frame = None
last_alert = 0

# NEW: message hold system
last_display_message = ""
message_time = 0
display_duration = 2   # seconds

while True:

    ret, frame = cap.read()
    if not ret:
        break

    # resize (performance improve)
    frame = cv2.resize(frame, (640, 480))
    height, width, _ = frame.shape

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    if prev_frame is None:
        prev_frame = gray
        continue

    # motion detection
    frame_diff = cv2.absdiff(prev_frame, gray)
    thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.dilate(thresh, None, iterations=2)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    obstacle_detected = False
    message = ""

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 4000:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        # draw box
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)

        obstacle_detected = True

        # -----------------------------
        # DISTANCE ESTIMATION
        # -----------------------------
        if area > 25000:
            distance = "VERY CLOSE"
            message = "Obstacle very close"
        elif area > 12000:
            distance = "CLOSE"
            message = "Obstacle nearby"
        else:
            distance = "FAR"
            message = "Obstacle far"

        # -----------------------------
        # POSITION CHECK
        # -----------------------------
        obj_center_x = x + w // 2

        if width//3 < obj_center_x < 2*width//3:
            position = "CENTER"
            message += " in front"
        elif obj_center_x <= width//3:
            position = "LEFT"
            message += " on left"
        else:
            position = "RIGHT"
            message += " on right"

        # store message (for stable display)
        last_display_message = f"{distance} - {position}"
        message_time = time.time()

    # -----------------------------
    # ALERT SYSTEM (voice + beep)
    # -----------------------------
    current_time = time.time()

    if obstacle_detected and (current_time - last_alert > 3):

        print(message)

        winsound.Beep(1000, 400)

        engine.say(message)
        engine.runAndWait()

        last_alert = current_time

    # -----------------------------
    # STABLE TEXT DISPLAY (NO BLINK)
    # -----------------------------
    if time.time() - message_time < display_duration:
        cv2.putText(frame, last_display_message, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 3)

    prev_frame = gray

    cv2.imshow("Smart Vision Glasses", frame)

    # ESC to exit (lag controlled)
    if cv2.waitKey(30) == 27:
        break

cap.release()
cv2.destroyAllWindows()
