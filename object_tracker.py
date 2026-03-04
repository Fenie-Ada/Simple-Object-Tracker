# object_tracker.py
from pycentroid.centroid_tracker import CentroidTracker

import cv2
import numpy as np
import time


net = cv2.dnn.readNetFromTensorflow(
    "frozen_inference_graph.pb",
    "ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt"
)

net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

CUP_CLASS_ID = 47

tracker = CentroidTracker(max_disappeared=50)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

prev_time = time.time()

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    if not ret:
        break

    h, w = frame.shape[:2]

    # prepare blob (model expects 320×320)
    blob = cv2.dnn.blobFromImage(
        frame, scalefactor=1/127.5, size=(320,320),
        mean=(127.5,127.5,127.5), swapRB=True, crop=False
    )

    net.setInput(blob)
    detections = net.forward()

    rects = []
    confidences = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence < 0.4:
            continue

        class_id = int(detections[0, 0, i, 1])
        if class_id != CUP_CLASS_ID:
            continue

        # bounding box
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (x1, y1, x2, y2) = box.astype("int")

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        rects.append((x1,y1,x2,y2))
        confidences.append(float(confidence))

    # apply NMS
    if len(rects) > 0:
        boxes_xywh = [[x1, y1, x2-x1, y2-y1] for (x1,y1,x2,y2) in rects]
        indices = cv2.dnn.NMSBoxes(boxes_xywh, confidences, score_threshold=0.4, nms_threshold=0.3)
        rects = [rects[i] for i in indices.flatten()]

    # update tracker
    objects = tracker.update(rects)

    # draw results
    for (object_id, centroid) in objects.items():
        # find closest detection to this centroid (for drawing box)
        # (very naive – in real code you would keep box per track)
        x, y = centroid
        cv2.circle(frame, (x,y), 5, (0,255,0), -1)
        cv2.putText(frame, f"Cup {object_id}", (x-10, y-20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    # draw current detections as thin boxes (optional)
    for (x1,y1,x2,y2) in rects:
        cv2.rectangle(frame, (x1,y1), (x2,y2), (0,180,255), 1)

    # FPS
    now = time.time()
    fps = 1 / (now - prev_time) if now > prev_time else 0
    prev_time = now
    cv2.putText(frame, f"FPS: {fps:.1f}", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

    cv2.imshow("Cup Tracker (Press q to exit)", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == ord('Q'):
        break

cap.release()
cv2.destroyAllWindows()