"""Shared tracking and framing operations for races with up to eight athletes."""

import cv2
import numpy as np


MAX_RUNNERS = 8
RUNNER_COLORS = [(60,220,190),(250,190,80),(90,150,255),(220,100,225),
                 (90,240,100),(250,150,160),(240,220,90),(155,170,255)]


def union_boxes(paths):
    """Return the frame-by-frame bounding rectangle containing every runner."""
    values=np.asarray(paths,dtype=float)
    left=values[:,:,0].min(axis=0)
    top=values[:,:,1].min(axis=0)
    right=(values[:,:,0]+values[:,:,2]).max(axis=0)
    bottom=(values[:,:,1]+values[:,:,3]).max(axis=0)
    return np.column_stack((left,top,right-left,bottom-top))


def group_reframe(frame,box,fraction=.72,size=(960,540)):
    x,y,w,h=box
    ow,oh=size
    sh,sw=frame.shape[:2]
    # Fit both the width and height of the group, never cut off an outer runner.
    fit=min(ow*.94/max(w,1),oh*max(.55,fraction)/max(h,1))
    minimum=max(ow/sw,oh/sh)
    scale=fit
    if fit<minimum and w*minimum<=ow and h*minimum<=oh:
        scale=minimum
    cw,ch=ow/scale,oh/scale
    cx=np.clip(x+w/2,cw/2,sw-cw/2) if cw<=sw else sw/2
    cy=np.clip(y+h/2,ch/2,sh-ch/2) if ch<=sh else sh/2
    return cv2.warpAffine(frame,np.float32([[scale,0,ow/2-scale*cx],[0,scale,oh/2-scale*cy]]),size,
                          flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(20,20,20))


def jersey_signature(frame,box):
    x,y,w,h=box
    height,width=frame.shape[:2]
    left=max(0,int(x+w*.26)); right=min(width,int(x+w*.74))
    top=max(0,int(y+h*.19)); bottom=min(height,int(y+h*.51))
    if right-left<4 or bottom-top<4:
        return None
    patch=cv2.cvtColor(frame[top:bottom,left:right],cv2.COLOR_BGR2HSV)
    saturated=(patch[:,:,1]>65)&(patch[:,:,2]>45)
    if saturated.mean()<.28:
        return None
    hist=np.bincount((patch[:,:,0][saturated]//15).ravel(),minlength=12).astype(np.float32)
    return hist/max(hist.sum(),1)


def track_athlete(source,anchors,count,progress=lambda _:None,window=None,fast=True):
    """Track independently in both directions from explicit manual positions."""
    first,last=window or (0,count)
    local={i:box for i,box in anchors.items() if first<=i<last}
    if not local:
        nearest=min(anchors,key=lambda i:abs(i-(first+last)/2))
        local={nearest:anchors[nearest]}
        first=min(first,nearest);last=max(last,nearest+1)
    anchors=local
    starts=sorted(anchors)
    result={i:tuple(box) for i,box in anchors.items()}
    cap=cv2.VideoCapture(str(source))
    fps=cap.get(cv2.CAP_PROP_FPS) or 30
    stride=max(1,round(fps/(15 if fast else 20)))
    try:
        for k,start in enumerate(starts):
            previous=starts[k-1] if k else first-1
            following=starts[k+1] if k+1<len(starts) else last
            # Each interval is tracked from both ends. Manual references always win.
            for direction,stop in ((1,following),(-1,previous)):
                cap.set(cv2.CAP_PROP_POS_FRAMES,start)
                ok,frame=cap.read()
                if not ok:
                    continue
                h,w=frame.shape[:2]
                scale=min(1,(480 if fast else 640)/w)
                shape=(round(w*scale),round(h*scale))
                if fast:
                    tracker=cv2.TrackerKCF_create()
                else:
                    params=cv2.TrackerCSRT_Params()
                    params.admm_iterations=2
                    params.number_of_scales=17
                    tracker=cv2.TrackerCSRT_create(params)
                initial=tuple(round(v*scale) for v in anchors[start])
                if initial[2]<2 or initial[3]<2:
                    continue
                tracker.init(cv2.resize(frame,shape),initial)
                jersey=jersey_signature(frame,anchors[start])
                mismatches=0
                previous_box=np.asarray(anchors[start],dtype=float)
                for i in range(start+direction,stop,direction):
                    if direction==-1:
                        if abs(i-start)%stride:
                            continue
                        cap.set(cv2.CAP_PROP_POS_FRAMES,i)
                    ok,frame=cap.read()
                    if not ok:
                        break
                    if abs(i-start)%stride:
                        continue
                    ok,box=tracker.update(cv2.resize(frame,shape))
                    if not ok:
                        break
                    converted=np.asarray(box,dtype=float)/scale
                    signature=jersey_signature(frame,converted) if jersey is not None else None
                    if jersey is not None and signature is not None:
                        affinity=float(np.sqrt(jersey*signature).sum())
                        if affinity<.43:
                            mismatches+=1
                            if mismatches>=2:break
                            continue
                    if np.linalg.norm((converted[:2]+converted[2:]/2)-(previous_box[:2]+previous_box[2:]/2))>max(previous_box[3]*1.1,converted[3]*1.1):
                        break
                    mismatches=0
                    previous_box=converted
                    if i not in anchors:
                        if i in result:
                            # Prefer the estimate nearest its manual anchor.
                            midpoint=(start+previous)/2 if direction==-1 else (start+following)/2
                            if direction==-1 and i>=midpoint:
                                result[i]=tuple(converted)
                        else:
                            result[i]=tuple(converted)
                    if len(result)%10==0:
                        progress(min(1,len(result)*stride/max(1,last-first)))
    finally:
        cap.release()
    progress(1)
    return result
