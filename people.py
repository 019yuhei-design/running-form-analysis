"""Detect the selectable athletes visible in a single reference frame."""

from pathlib import Path
import cv2
import numpy as np


def detect_people(image,max_people=8,thorough=False):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions,vision

    height,width=image.shape[:2]
    model=Path(__file__).with_name('pose_landmarker_lite.task')
    options=vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE,num_poses=max_people,
        min_pose_detection_confidence=.35,min_pose_presence_confidence=.35)
    candidates=[]
    def scan(detector,x0,y0,x1,y1):
        crop=image[y0:y1,x0:x1];h,w=crop.shape[:2]
        scale=min(1,800/max(h,w))
        small=cv2.resize(crop,(round(w*scale),round(h*scale))) if scale<1 else crop
        result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)))
        for pose_index,pose in enumerate(result.pose_landmarks):
            visible=[p for p in pose if p.visibility>=.30]
            if len(visible)<6:continue
            if sum(pose[j].visibility>=.30 for j in (11,12,23,24))<2:continue
            xy=np.array([[x0+p.x*w,y0+p.y*h] for p in visible])
            lo=xy.min(axis=0);hi=xy.max(axis=0);span=hi-lo; margin=np.maximum(span*.14,[7,10])
            lo=np.maximum(lo-margin,[0,0]);hi=np.minimum(hi+margin,[width,height])
            if hi[1]-lo[1]<18 or hi[0]-lo[0]<8:continue
            box=np.r_[lo,hi-lo]
            duplicate=None
            skeleton=[[round(float(x0+p.x*w),1),round(float(y0+p.y*h),1),round(float(p.visibility),2)] for p in pose]
            body=np.mean(np.asarray(skeleton)[[11,12,23,24],:2],axis=0)
            for index,candidate in enumerate(candidates):
                old=np.asarray(candidate['box']); a=np.maximum(box[:2],old[:2]); b=np.minimum(box[:2]+box[2:],old[:2]+old[2:]); intersection=np.prod(np.maximum(b-a,0))
                old_body=np.mean(np.asarray(candidate['skeleton'])[[11,12,23,24],:2],axis=0)
                iou=intersection/max(1,box[2]*box[3]+old[2]*old[3]-intersection)
                containment=intersection/max(1,min(box[2]*box[3],old[2]*old[3]))
                # Overlapping boxes can belong to distinct runners. Suppress
                # only when the detected upper-body centres also agree.
                distance=np.linalg.norm(body-old_body)
                if ((iou>.40 and distance<max(10,min(box[3],old[3])*.20)) or
                    (containment>.78 and distance<max(12,min(box[3],old[3])*.34))):
                    duplicate=index;break
            if duplicate is not None and len(visible)<=candidates[duplicate]['visible']:
                continue
            if duplicate is None or len(visible)>candidates[duplicate]['visible']:
                # Prefer a clearly visible runner near the centre, with a
                # sideways torso and visible legs. This is a recommendation,
                # so the user can still tap another detected person.
                side=.5
                if pose_index<len(result.pose_world_landmarks):
                    world=np.array([[p.x,p.y,p.z] for p in result.pose_world_landmarks[pose_index]])
                    lateral=(world[12]-world[11])+(world[24]-world[23])
                    side=abs(lateral[2])/max(np.linalg.norm(lateral[[0,2]]),.001)
                visibility=float(np.mean([pose[j].visibility for j in (11,12,23,24,25,26,27,28)]))
                centre=1-min(1,abs((box[0]+box[2]/2)/width-.5)*2)
                prominence=min(1,box[3]/max(1,height*.7))
                score=.45*prominence+.20*centre+.20*visibility+.15*side
                entry={'box':[round(float(v),1) for v in box],'skeleton':skeleton,'score':round(float(score),3),'side':round(float(side),3),'visible':len(visible)}
                if duplicate is None:candidates.append(entry)
                else:candidates[duplicate]=entry
    with vision.PoseLandmarker.create_from_options(options) as detector:
        scan(detector,0,0,width,height)
        distant=bool(candidates) and max(item['box'][3] for item in candidates)<height*.24
        if (thorough or not candidates or distant) and len(candidates)<max_people:
            # Overlapping subframes recover smaller runners missed by a full
            # frame pass. The extra work runs only on request or when no person
            # was found by the fast pass.
            for y0,y1 in [(0,round(height*.64)),(round(height*.36),height)]:
                for x0,x1 in [(0,round(width*.60)),(round(width*.40),width)]:
                    scan(detector,x0,y0,x1,y1)
                    if len(candidates)>=max_people:break
                if len(candidates)>=max_people:break
        if thorough and len(candidates)<max_people:
            # A second set of narrower overlapping crops catches small or
            # partly obscured runners at the boundaries of the first grid.
            for x0,x1 in [(0,round(width*.42)),(round(width*.29),round(width*.71)),(round(width*.58),width)]:
                for y0,y1 in [(0,round(height*.58)),(round(height*.42),height)]:
                    scan(detector,x0,y0,x1,y1)
                    if len(candidates)>=max_people:break
                if len(candidates)>=max_people:break
    candidates.sort(key=lambda item:item['score'],reverse=True)
    candidates=candidates[:max_people]
    candidates.sort(key=lambda item:item['box'][0]+item['box'][2]/2)
    for item in candidates:item.pop('visible',None)
    return candidates[:max_people]
