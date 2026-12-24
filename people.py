"""Detect the selectable athletes visible in a single reference frame."""

from pathlib import Path
import logging
import cv2
import numpy as np


PERSON_MODEL=Path(__file__).with_name('efficientdet_lite0.tflite')


def overlap(a,b):
    a=np.asarray(a);b=np.asarray(b)
    intersection=np.prod(np.maximum(0,np.minimum(a[:2]+a[2:],b[:2]+b[2:])-np.maximum(a[:2],b[:2])))
    area_a=a[2]*a[3];area_b=b[2]*b[3]
    return intersection/max(1,area_a+area_b-intersection),intersection/max(1,min(area_a,area_b))


def person_boxes(image,thorough):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions,vision

    height,width=image.shape[:2]
    boxes=[]
    options=vision.ObjectDetectorOptions(base_options=BaseOptions(model_asset_path=str(PERSON_MODEL)),
        running_mode=vision.RunningMode.IMAGE,category_allowlist=['person'],
        score_threshold=.26 if thorough else .35,max_results=20)

    def scan(detector,x0,y0,x1,y1):
        crop=image[y0:y1,x0:x1]
        result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)))
        for detected in result.detections:
            rect=detected.bounding_box
            x=max(0,x0+rect.origin_x);y=max(0,y0+rect.origin_y)
            right=min(width,x0+rect.origin_x+rect.width);bottom=min(height,y0+rect.origin_y+rect.height)
            box=[x,y,right-x,bottom-y]
            if box[2]<8 or box[3]<12:continue
            confidence=float(detected.categories[0].score)
            clipped=(x0>0 and x<=x0+2) or (x1<width and right>=x1-2) or (y0>0 and y<=y0+2) or (y1<height and bottom>=y1-2)
            if clipped:confidence*=.80
            duplicate=None
            for index,old in enumerate(boxes):
                iou,containment=overlap(box,old['box'])
                center=np.asarray(box[:2])+np.asarray(box[2:])/2
                old_center=np.asarray(old['box'][:2])+np.asarray(old['box'][2:])/2
                if iou>.48 or (containment>.82 and np.linalg.norm(center-old_center)<max(12,min(box[3],old['box'][3])*.30)):
                    duplicate=index;break
            entry={'box':box,'confidence':confidence}
            if duplicate is None:boxes.append(entry)
            elif confidence>boxes[duplicate]['confidence']:boxes[duplicate]=entry

    with vision.ObjectDetector.create_from_options(options) as detector:
        scan(detector,0,0,width,height)
        distant=bool(boxes) and np.median([item['box'][3] for item in boxes])<height*.28
        if thorough and (len(boxes)<8 or distant):
            for y0,y1 in [(0,round(height*.70)),(round(height*.30),height)]:
                for x0,x1 in [(0,round(width*.65)),(round(width*.35),width)]:
                    scan(detector,x0,y0,x1,y1)
    # A zoomed-in runner can produce a second, partial detection on a tile.
    # Keep small runners on the track, but remove distant background figures
    # above the track when a large foreground subject is visible.
    large=any(p['box'][3]>.42*height and p['confidence']>.6 for p in boxes)
    filtered=[]
    for person in sorted(boxes,key=lambda p:p['confidence'],reverse=True):
        x,y,w,h=person['box']
        if large and h<.20*height and y+h<.26*height:continue
        if person['confidence']<.4 and any(
            old['confidence']>.65 and overlap(person['box'],old['box'])[1]>.65
            for old in filtered
        ):continue
        filtered.append(person)
    return filtered


def pose_match(person,pose):
    box=person['box'];other=pose['box']
    iou,containment=overlap(box,other)
    torso=np.asarray(pose['skeleton'])[[11,12,23,24]]
    visible=torso[torso[:,2]>=.26,:2]
    if not len(visible):return 0.0
    center=visible.mean(axis=0)
    x,y,w,h=box
    if not (x-w*.12<=center[0]<=x+w*1.12 and y-h*.12<=center[1]<=y+h*1.12):return 0.0
    if iou<.22 and containment<.60:return 0.0
    return float(.65*iou+.35*containment)


def combine_people(objects,poses,height,width):
    """Keep independently detected people selectable when joints are uncertain."""
    candidates=[];used=set();matches={}
    pairs=sorted(((pose_match(person,pose),i,j) for i,person in enumerate(objects) for j,pose in enumerate(poses)),reverse=True)
    for score,i,j in pairs:
        if score<.35:break
        if i not in matches and j not in used:
            matches[i]=j;used.add(j)
    for i,person in enumerate(objects):
        confidence=person['confidence'];box=np.asarray(person['box'],dtype=float)
        margin=np.maximum(box[2:]*.06,[3,3]);lo=np.maximum(box[:2]-margin,0);hi=np.minimum(box[:2]+box[2:]+margin,[width,height])
        centre=1-min(1,abs((box[0]+box[2]/2)/width-.5)*2)
        prominence=min(1,max(box[2:])/max(1,height*.7))
        entry={'box':[round(float(v),1) for v in np.r_[lo,hi-lo]],'skeleton':None,'side':.5,
            'score':.42*prominence+.18*centre+.40*confidence,'person_confidence':round(confidence,3)}
        if i in matches:
            pose=poses[matches[i]]
            entry['skeleton']=pose['skeleton'];entry['side']=pose['side']
            entry['score']=max(entry['score'],pose['score'])+.05
        candidates.append(entry)
    for j,pose in enumerate(poses):
        if j in used or any(pose_match(person,pose)>.35 for person in objects):continue
        if pose['visible']>=9:candidates.append(pose)
    return candidates


def detect_people(image,max_people=8,thorough=False):
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions,vision

    height,width=image.shape[:2]
    try:
        objects=person_boxes(image,thorough)
    except (OSError,RuntimeError,ValueError):
        logging.getLogger(__name__).exception('Person detector unavailable; using pose detection')
        objects=[]
    objects.sort(key=lambda p:.5*p['confidence']+.3*min(1,max(p['box'][2:])/max(1,height*.7))+.2*(1-min(1,abs((p['box'][0]+p['box'][2]/2)/width-.5)*2)),reverse=True)
    model=Path(__file__).with_name('pose_landmarker_lite.task')
    options=vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.IMAGE,num_poses=max_people,
        min_pose_detection_confidence=.28,min_pose_presence_confidence=.28)
    candidates=[]
    def scan(detector,x0,y0,x1,y1,target=None):
        crop=image[y0:y1,x0:x1];h,w=crop.shape[:2]
        scale=min(1,800/max(h,w))
        small=cv2.resize(crop,(round(w*scale),round(h*scale))) if scale<1 else crop
        result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(small,cv2.COLOR_BGR2RGB)))
        for pose_index,pose in enumerate(result.pose_landmarks):
            visible=[p for p in pose if p.visibility>=.26]
            if len(visible)<5:continue
            if sum(pose[j].visibility>=.26 for j in (11,12,23,24))<2:continue
            xy=np.array([[x0+p.x*w,y0+p.y*h] for p in visible])
            lo=xy.min(axis=0);hi=xy.max(axis=0);span=hi-lo; margin=np.maximum(span*.14,[7,10])
            lo=np.maximum(lo-margin,[0,0]);hi=np.minimum(hi+margin,[width,height])
            if hi[1]-lo[1]<18 or hi[0]-lo[0]<8:continue
            box=np.r_[lo,hi-lo]
            duplicate=None
            skeleton=[[round(float(x0+p.x*w),1),round(float(y0+p.y*h),1),round(float(p.visibility),2)] for p in pose]
            if target is not None and pose_match(target,{'box':box,'skeleton':skeleton})<.35:continue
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
        attempts=0
        for person in objects[:max_people]:
            if any(pose_match(person,p)>.48 for p in candidates):continue
            if attempts>=(max_people if thorough else 2):break
            x,y,w,h=person['box'];margin=max(w,h)*.22
            scan(detector,max(0,round(x-margin)),max(0,round(y-margin)),min(width,round(x+w+margin)),min(height,round(y+h+margin)),person)
            attempts+=1
        distant=bool(candidates) and max(item['box'][3] for item in candidates)<height*.24
        if not objects and (thorough or not candidates or distant) and len(candidates)<max_people:
            # Overlapping subframes recover smaller runners missed by a full
            # frame pass. The extra work runs only on request or when no person
            # was found by the fast pass.
            for y0,y1 in [(0,round(height*.64)),(round(height*.36),height)]:
                for x0,x1 in [(0,round(width*.60)),(round(width*.40),width)]:
                    scan(detector,x0,y0,x1,y1)
                    if len(candidates)>=max_people:break
                if len(candidates)>=max_people:break
        if not objects and thorough and len(candidates)<max_people:
            # A second set of narrower overlapping crops catches small or
            # partly obscured runners at the boundaries of the first grid.
            for x0,x1 in [(0,round(width*.42)),(round(width*.29),round(width*.71)),(round(width*.58),width)]:
                for y0,y1 in [(0,round(height*.58)),(round(height*.42),height)]:
                    scan(detector,x0,y0,x1,y1)
                    if len(candidates)>=max_people:break
                if len(candidates)>=max_people:break
    if objects:candidates=combine_people(objects,candidates,height,width)
    candidates.sort(key=lambda item:item['score'],reverse=True)
    candidates=candidates[:max_people]
    candidates.sort(key=lambda item:item['box'][0]+item['box'][2]/2)
    for item in candidates:
        item.pop('visible',None)
        item['score']=round(float(item['score']),3)
    return candidates[:max_people]
