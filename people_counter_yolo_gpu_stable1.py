import cv2
import time
import numpy as np
from ultralytics import YOLO

DEV = "/dev/video0"
W, H = 640, 480
FPS_TARGET = 30

MODEL = "yolov8n.pt"
CONF = 0.35
IOU = 0.5

ROI = (80, 60, 560, 460)  # None pour désactiver
LINE_X = W // 2
LINE_THICK = 2
IN_L2R = True

SAVE = True
OUT = "/work/counter_yolo_gpu_ui.avi"
OUT_FPS = 20

MAX_DISTANCE = 60
MAX_MISSED = 10
UNLOCK_DIST = 80
COOLDOWN_SEC = 0.8

class CentroidTracker:
    def __init__(self, max_distance=60, max_missed=10):
        self.next_id = 1
        self.objects = {}
        self.missed = {}
        self.max_distance = max_distance
        self.max_missed = max_missed

    def update(self, detections):
        if len(detections) == 0:
            remove = []
            for oid in list(self.missed.keys()):
                self.missed[oid] += 1
                if self.missed[oid] > self.max_missed:
                    remove.append(oid)
            for oid in remove:
                self.objects.pop(oid, None)
                self.missed.pop(oid, None)
            return self.objects

        if len(self.objects) == 0:
            for c in detections:
                self.objects[self.next_id] = c
                self.missed[self.next_id] = 0
                self.next_id += 1
            return self.objects

        obj_ids = list(self.objects.keys())
        obj_centroids = [self.objects[i] for i in obj_ids]

        D = np.zeros((len(obj_centroids), len(detections)), dtype=np.float32)
        for i, (ox, oy) in enumerate(obj_centroids):
            for j, (dx, dy) in enumerate(detections):
                D[i, j] = np.hypot(ox - dx, oy - dy)

        used_obj = set()
        used_det = set()

        while True:
            min_val = None
            min_i = min_j = None
            for i in range(D.shape[0]):
                if i in used_obj:
                    continue
                for j in range(D.shape[1]):
                    if j in used_det:
                        continue
                    v = D[i, j]
                    if min_val is None or v < min_val:
                        min_val = v
                        min_i, min_j = i, j
            if min_val is None:
                break
            if min_val <= self.max_distance:
                oid = obj_ids[min_i]
                self.objects[oid] = detections[min_j]
                self.missed[oid] = 0
                used_obj.add(min_i)
                used_det.add(min_j)
            else:
                break

        for i, oid in enumerate(obj_ids):
            if i not in used_obj:
                self.missed[oid] += 1
                if self.missed[oid] > self.max_missed:
                    self.objects.pop(oid, None)
                    self.missed.pop(oid, None)

        for j, det in enumerate(detections):
            if j not in used_det:
                self.objects[self.next_id] = det
                self.missed[self.next_id] = 0
                self.next_id += 1

        return self.objects

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def main():
    global LINE_X, IN_L2R, ROI, CONF

    cap = cv2.VideoCapture(DEV, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit("❌ camera /dev/video0 not opened")

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FPS, FPS_TARGET)

    model = YOLO(MODEL)
    tracker = CentroidTracker(MAX_DISTANCE, MAX_MISSED)

    writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"MJPG"), OUT_FPS, (W, H)) if SAVE else None
    if writer:
        print("🎥 recording:", OUT)

    last_x = {}
    locked = set()
    last_count_t = {}

    present = inc = outc = 0
    prev_t = time.time()
    fps_smooth = 0.0

    print("✅ UI running")
    print("Touches: Q quitter | A/D ligne | T inverse IN/OUT | R reset | S save on/off | +/- conf")

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.02)
            continue

        if frame.shape[1] != W or frame.shape[0] != H:
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_LINEAR)

        if ROI is not None:
            x1, y1, x2, y2 = ROI
            roi = frame[y1:y2, x1:x2]
        else:
            x1 = y1 = 0
            x2 = W
            y2 = H
            roi = frame

        res = model.predict(
            source=roi,
            device=0,
            conf=CONF,
            iou=IOU,
            classes=[0],
            verbose=False
        )[0]

        detections = []
        if res.boxes is not None and res.boxes.xyxy is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.detach().cpu().numpy()
            for (xA, yA, xB, yB) in boxes:
                xA, yA, xB, yB = int(xA)+x1, int(yA)+y1, int(xB)+x1, int(yB)+y1
                cx = (xA + xB) // 2
                cy = (yA + yB) // 2
                detections.append((cx, cy))
                cv2.rectangle(frame, (xA, yA), (xB, yB), (255, 0, 0), 2)
                cv2.circle(frame, (cx, cy), 4, (255, 0, 0), -1)

        objs = tracker.update(detections)
        now = time.time()

        LINE_X = clamp(LINE_X, 0, W - 1)
        cv2.line(frame, (LINE_X, 0), (LINE_X, H), (0, 255, 0), LINE_THICK)

        if ROI is not None:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 80, 80), 1)

        for oid, (cx, cy) in objs.items():
            px = last_x.get(oid)
            last_x[oid] = cx

            cv2.putText(frame, f"ID {oid}", (cx + 6, cy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1)

            if px is None:
                continue

            crossed_r = px < LINE_X and cx >= LINE_X
            crossed_l = px > LINE_X and cx <= LINE_X

            if oid in locked and abs(cx - LINE_X) > UNLOCK_DIST:
                locked.remove(oid)

            if now - last_count_t.get(oid, 0.0) < COOLDOWN_SEC:
                continue
            if oid in locked:
                continue

            if IN_L2R:
                if crossed_r:
                    inc += 1
                    present += 1
                    locked.add(oid)
                    last_count_t[oid] = now
                elif crossed_l:
                    outc += 1
                    present = max(0, present - 1)
                    locked.add(oid)
                    last_count_t[oid] = now
            else:
                if crossed_l:
                    inc += 1
                    present += 1
                    locked.add(oid)
                    last_count_t[oid] = now
                elif crossed_r:
                    outc += 1
                    present = max(0, present - 1)
                    locked.add(oid)
                    last_count_t[oid] = now

        dt = now - prev_t
        prev_t = now
        fps = (1.0 / dt) if dt > 1e-6 else 0.0
        fps_smooth = 0.9 * fps_smooth + 0.1 * fps

        cv2.rectangle(frame, (10, 10), (420, 105), (0, 0, 0), -1)
        cv2.putText(frame, f"Present: {present}", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 0), 2)
        cv2.putText(frame, f"IN: {inc}  OUT: {outc}  FPS: {fps_smooth:.1f}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
        cv2.putText(frame, f"CONF: {CONF:.2f}", (300, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("People Counter YOLO GPU (UI)", frame)

        if writer:
            writer.write(frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('a'):
            LINE_X = max(0, LINE_X - 5)
        elif key == ord('d'):
            LINE_X = min(W - 1, LINE_X + 5)
        elif key == ord('t'):
            IN_L2R = not IN_L2R
            print("🔁 IN_L2R =", IN_L2R)
        elif key == ord('r'):
            present = inc = outc = 0
            locked.clear()
            last_count_t.clear()
            print("🔄 reset")
        elif key == ord('s'):
            SAVE_STATE = (writer is not None)
            if SAVE_STATE:
                writer.release()
                writer = None
                print("🎥 recording OFF")
            else:
                writer = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"MJPG"), OUT_FPS, (W, H))
                print("🎥 recording ON")
        elif key == ord('+') or key == ord('='):
            CONF = min(0.90, CONF + 0.02)
        elif key == ord('-') or key == ord('_'):
            CONF = max(0.05, CONF - 0.02)

    cap.release()
    if writer:
        writer.release()
        print("🎥 saved:", OUT)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()