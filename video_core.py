"""Video framing used by the browser application."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from race_view import union_boxes
from web_encoder import video_encoder, output_size


def interpolate(anchors,count):
    indices=sorted(anchors)
    values=np.asarray([anchors[i] for i in indices],dtype=float)
    result=np.column_stack([np.interp(np.arange(count),indices,values[:,col]) for col in range(4)])
    for col in range(4):
        result[:,col]=np.convolve(np.pad(result[:,col],3,mode='edge'),np.ones(7)/7,mode='valid')
    return result


def camera_path(paths,width,height,fps,size,angles=None):
    """Smooth the camera in source coordinates without blending video frames."""
    bounds=union_boxes(paths)
    centers=bounds[:,:2]+bounds[:,2:]/2
    centers=median_filter(centers,size=(3,1),mode='nearest')
    centers=gaussian_filter1d(centers,max(1,fps*.17),axis=0,mode='nearest')
    ow,oh=size
    minimum=max(ow/width,oh/height)
    fraction=.74 if angles is not None else .65
    target=np.minimum(ow*.84/np.maximum(bounds[:,2],1),oh*fraction/np.maximum(bounds[:,3],1))
    zoom=np.clip(target,minimum,minimum*1.7)
    zoom=gaussian_filter1d(zoom,max(1,fps*.38),mode='nearest')
    # Stay inside the original picture and avoid hard stops at its edges.
    span=np.array([ow,oh])
    if angles is not None:
        span=np.cos(angles[:,None])*span+np.abs(np.sin(angles[:,None]))*span[::-1]
        zoom=np.maximum(zoom,np.max(span/[width,height],axis=1))
    half=span/(2*zoom[:,None])
    limit=np.array([width,height])-half
    centers=np.clip(centers,half,limit)
    centers=gaussian_filter1d(centers,max(1,fps*.08),axis=0,mode='nearest')
    centers=np.clip(centers,half,limit)
    return np.column_stack((centers,zoom))


def lane_angles(cap,start,end,fps):
    """Estimate a gentle camera roll from long white lane markings."""
    samples=[];angles=[]
    stride=max(1,round(fps/8))
    cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    for i in range(end-start):
        ok,frame=cap.read()
        if not ok:break
        if i%stride:continue
        image=cv2.resize(frame,(480,270),interpolation=cv2.INTER_AREA)
        paint=cv2.inRange(cv2.cvtColor(image,cv2.COLOR_BGR2HSV),(0,0,150),(180,90,255))
        lines=cv2.HoughLinesP(cv2.Canny(paint[135:250],50,150),1,np.pi/360,38,minLineLength=75,maxLineGap=8)
        if lines is None:continue
        slopes=[(y2-y1)/(x2-x1) for x1,y1,x2,y2 in lines.reshape(-1,4) if abs(x2-x1)>75 and abs(y2-y1)<.20*abs(x2-x1)]
        if len(slopes)>=2:
            samples.append(i);angles.append(np.arctan(np.median(slopes)))
    if len(samples)<2:return np.zeros(end-start)
    roll=np.interp(np.arange(end-start),samples,angles)
    return gaussian_filter1d(roll,max(1,fps*.18),mode='nearest')


def profile_section(source,paths,window,progress):
    """Locate a continuous side-on shot and refine the camera with torso landmarks."""
    from side_view import estimate
    start,end=window
    angles=[]
    refined=[]
    for index,path in enumerate(paths):
        image_points={}
        poses,fps=estimate(source,path,lambda p:progress((index+p/70)*45/len(paths)),
                           window,sample_rate=12,image_points=image_points)
        frames=[];scores=[];boxes=[]
        for frame,xy in image_points.items():
            world,visible=poses[frame]
            if np.mean(visible[[11,12,23,24,25,26]])<.35:continue
            axis=world[12]-world[11]+world[24]-world[23]
            side=abs(axis[2])/max(np.linalg.norm(axis[[0,2]]),.001)
            hip=xy[[23,24]].mean(axis=0)
            shoulders=xy[[11,12]].mean(axis=0)
            torso=np.linalg.norm(hip-shoulders)
            if torso<6:continue
            spread=abs(xy[11,0]-xy[12,0])+abs(xy[23,0]-xy[24,0])
            scores.append(.7*side+.3*np.clip(1-spread/(1.6*torso),0,1))
            frames.append(frame)
            height=torso*3.65
            center=(hip+shoulders)/2
            boxes.append([center[0]-height*.32,center[1]-height*.43,height*.64,height])
        if len(frames)<3:raise ValueError('横向きの姿勢が見える場面で選手を選び直してください。')
        times=np.arange(start,end)
        score=np.interp(times,frames,scores,left=0,right=0)
        score[np.min(abs(times[:,None]-np.asarray(frames)),axis=1)>fps*.18]=0
        angles.append(gaussian_filter1d(score,max(1,fps*.1)))
        refined.append(np.column_stack([np.interp(times,frames,col) for col in np.asarray(boxes).T]))
    side=np.min(angles,axis=0)
    peak=int(np.argmax(side))
    if side[peak]<.55:raise ValueError('真横に近い場面が見つかりません。実写追尾を選んでください。')
    threshold=max(.55,side[peak]-.12)
    first=last=peak
    while first>0 and side[first-1]>=threshold:first-=1
    while last+1<len(side) and side[last+1]>=threshold:last+=1
    if last-first<fps*.35:raise ValueError('横向きの場面が短いため、実写追尾を選んでください。')
    return (start+first,start+last+1),[path[first:last+1] for path in refined]


def export_broadcast(source,destination,paths,progress,quality='fast',section=None):
    cap=cv2.VideoCapture(str(source))
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps=cap.get(cv2.CAP_PROP_FPS) or 30
    size=output_size(quality)
    start,end=section or (0,count)
    angles=lane_angles(cap,start,end,fps) if section else None
    if section:cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    camera=camera_path(paths,cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT),fps,size,angles)
    out_fps=min(fps,30 if quality=='fast' else 60)
    next_frame=0
    try:
        audio_range=(start/fps,(end-start)/fps) if section else None
        with video_encoder(destination,source,out_fps,quality,audio_range) as write:
            for i in range(end-start):
                ok,frame=cap.read()
                if not ok:
                    break
                if i+0.01<next_frame:continue
                next_frame+=fps/out_fps
                cx,cy,scale=camera[min(i,len(camera)-1)]
                angle=0 if angles is None else np.degrees(angles[i])
                transform=cv2.getRotationMatrix2D((cx,cy),angle,scale)
                transform[:,2]+=[size[0]/2-cx,size[1]/2-cy]
                write(cv2.warpAffine(frame,transform,size,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
                if i%10==0:
                    progress(90*(i+1)/(end-start))
    finally:
        cap.release()
    progress(100)
