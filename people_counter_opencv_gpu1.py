import cv2, time, numpy as np

DEV="/dev/video0"
W,H=640,480
ROI=None          # mets None au début, on remet ROI après
LINE_X=W//2
IN_L2R=True

MIN_AREA=9000
MAX_AREA=200000

MAX_DISTANCE=80
MAX_MISSED=12
COOLDOWN_SEC=0.8
UNLOCK_DIST=100

SHOW_IDS=False
SAVE=False

class CentroidTracker:
    def __init__(self, max_distance=80, max_missed=12):
        self.next_id=1
        self.objects={}
        self.missed={}
        self.max_distance=max_distance
        self.max_missed=max_missed
    def update(self, dets):
        if len(dets)==0:
            kill=[]
            for oid in list(self.missed.keys()):
                self.missed[oid]+=1
                if self.missed[oid]>self.max_missed: kill.append(oid)
            for oid in kill:
                self.objects.pop(oid,None); self.missed.pop(oid,None)
            return self.objects
        if len(self.objects)==0:
            for c in dets:
                self.objects[self.next_id]=c; self.missed[self.next_id]=0; self.next_id+=1
            return self.objects
        obj_ids=list(self.objects.keys())
        obj_pts=[self.objects[i] for i in obj_ids]
        D=np.zeros((len(obj_pts),len(dets)),np.float32)
        for i,(ox,oy) in enumerate(obj_pts):
            for j,(dx,dy) in enumerate(dets):
                D[i,j]=np.hypot(ox-dx, oy-dy)
        used_o=set(); used_d=set()
        while True:
            mv=None; mi=mj=None
            for i in range(D.shape[0]):
                if i in used_o: continue
                for j in range(D.shape[1]):
                    if j in used_d: continue
                    v=D[i,j]
                    if mv is None or v<mv: mv=v; mi=i; mj=j
            if mv is None: break
            if mv<=self.max_distance:
                oid=obj_ids[mi]
                self.objects[oid]=dets[mj]; self.missed[oid]=0
                used_o.add(mi); used_d.add(mj)
            else:
                break
        for i,oid in enumerate(obj_ids):
            if i not in used_o:
                self.missed[oid]+=1
                if self.missed[oid]>self.max_missed:
                    self.objects.pop(oid,None); self.missed.pop(oid,None)
        for j,det in enumerate(dets):
            if j not in used_d:
                self.objects[self.next_id]=det; self.missed[self.next_id]=0; self.next_id+=1
        return self.objects

def main():
    global LINE_X, IN_L2R

    cap=cv2.VideoCapture(DEV, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUYV"))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit("camera not opened")

    # ✅ warmup camera (auto exposure)
    for _ in range(30):
        cap.read()

    mog2=cv2.createBackgroundSubtractorMOG2(history=600, varThreshold=90, detectShadows=False)
    k_open=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    k_close=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))

    tracker=CentroidTracker(MAX_DISTANCE, MAX_MISSED)
    last_x={}
    locked=set()
    last_t={}

    present=inc=outc=0
    prev=time.time(); fps_s=0.0

    print("Q quit | A/D line | T invert | R reset")

    while True:
        ok,frame=cap.read()
        if not ok or frame is None:
            time.sleep(0.01); continue
        if frame.shape[:2]!=(H,W):
            frame=cv2.resize(frame,(W,H))

        if ROI is not None:
            x1,y1,x2,y2=ROI
            view=frame[y1:y2, x1:x2]
        else:
            x1=y1=0; x2=W; y2=H
            view=frame

        gray=cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        gray=cv2.GaussianBlur(gray,(7,7),0)

        # ✅ learningRate fixé (sinon écran blanc)
        fg=mog2.apply(gray, learningRate=0.01)

        fg=cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open, iterations=1)
        fg=cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close, iterations=2)

        contours,_=cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        det=[]
        for c in contours:
            area=cv2.contourArea(c)
            if area<MIN_AREA or area>MAX_AREA:
                continue
            rx,ry,rw,rh=cv2.boundingRect(c)
            cx=rx+rw//2 + x1
            cy=ry+rh//2 + y1
            det.append((cx,cy))
            cv2.rectangle(frame,(rx+x1,ry+y1),(rx+x1+rw,ry+y1+rh),(255,0,0),2)

        objs=tracker.update(det)
        now=time.time()

        cv2.line(frame,(LINE_X,0),(LINE_X,H),(0,255,0),2)

        for oid,(cx,cy) in objs.items():
            px=last_x.get(oid); last_x[oid]=cx
            if SHOW_IDS:
                cv2.putText(frame,f"ID{oid}",(cx+6,cy-6),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)
            if px is None: 
                continue

            crossed_r = px < LINE_X and cx >= LINE_X
            crossed_l = px > LINE_X and cx <= LINE_X

            if oid in locked and abs(cx-LINE_X)>UNLOCK_DIST:
                locked.remove(oid)

            if now - last_t.get(oid,0) < COOLDOWN_SEC:
                continue
            if oid in locked:
                continue

            if IN_L2R:
                if crossed_r:
                    inc+=1; present+=1; locked.add(oid); last_t[oid]=now
                elif crossed_l:
                    outc+=1; present=max(0,present-1); locked.add(oid); last_t[oid]=now
            else:
                if crossed_l:
                    inc+=1; present+=1; locked.add(oid); last_t[oid]=now
                elif crossed_r:
                    outc+=1; present=max(0,present-1); locked.add(oid); last_t[oid]=now

        dt=now-prev; prev=now
        fps=(1.0/dt) if dt>1e-6 else 0.0
        fps_s=0.9*fps_s+0.1*fps

        cv2.rectangle(frame,(10,10),(430,95),(0,0,0),-1)
        cv2.putText(frame,f"P:{present} IN:{inc} OUT:{outc}",(20,45),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
        cv2.putText(frame,f"FPS:{fps_s:.1f}",(20,80),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,255,0),2)

        cv2.imshow("OpenCV Counter (no AI)", frame)
        cv2.imshow("Mask", fg)

        key=cv2.waitKey(1) & 0xFF
        if key==ord('q'):
            break
        elif key==ord('a'):
            LINE_X=max(0,LINE_X-5)
        elif key==ord('d'):
            LINE_X=min(W-1,LINE_X+5)
        elif key==ord('t'):
            IN_L2R=not IN_L2R
        elif key==ord('r'):
            present=inc=outc=0; locked.clear(); last_t.clear()

    cap.release()
    cv2.destroyAllWindows()

if __name__=="__main__":
    main()