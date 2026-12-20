"""Generate a continuous side-follow shot using an actual side-view gait cycle."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import mediapipe as mp
import numpy as np
from scipy.ndimage import gaussian_filter1d
from mediapipe.tasks.python import BaseOptions, vision

from side_view import MODEL, SIZE, estimate, prepare, region
from photo_side import reference_image


def select_cycle(poses, fps, boxes, hint=None):
    plane, _, _, valid=prepare(poses,fps)
    joints=[11,12,13,14,15,16,23,24,25,26,27,28,31,32]
    points=plane[:,joints]
    points-=points[:,6:8].mean(axis=1,keepdims=True)
    side=np.zeros(len(poses))
    for i,pose in enumerate(poses):
        if pose is not None:
            p,vis=pose
            lateral=(p[12]-p[11])+(p[24]-p[23])
            side[i]=abs(lateral[2])/max(np.linalg.norm(lateral[[0,2]]),.001)
    candidates=[]
    for first in range(len(poses)):
        for period in range(max(5,round(fps*.45)),round(fps*1.65)+1):
            last=first+period
            if last>=len(poses) or poses[first] is None or poses[last] is None or not valid[first:last+1].all():
                continue
            profile=float(np.mean(side[first:last+1]))
            if profile<.55:
                continue
            error=np.sqrt(np.mean((points[first]-points[last])**2))/100
            height=1 if boxes is None else min(1,float(np.mean(boxes[first:last+1,3]))/420)
            proximity=0 if hint is None else abs((first+last)/2-hint)/max(len(poses),1)
            # A longer matching interval shows more of the actual variation in
            # the runner's gait before repeating.
            score=error+.65*(1-profile)+.30*(1-height)+.4*proximity-.12*min(period/fps,1.5)
            candidates.append((score,first,last))
    if not candidates:
        raise RuntimeError('真横から映った走りの周期を検出できませんでした。')
    _,first,last=min(candidates)
    return first,last


def cutouts(source,boxes,first,last,fps,compact=False):
    cap=cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    options=vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,output_segmentation_masks=True,
        min_pose_detection_confidence=.35,min_pose_presence_confidence=.35)
    samples=[]
    try:
        with vision.PoseLandmarker.create_from_options(options) as detector:
            for i in range(first,last+1):
                ok,frame=cap.read()
                if not ok:
                    break
                photo=region(frame,boxes[i]) if boxes is not None else cv2.resize(frame,(512,512))
                result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(photo,cv2.COLOR_BGR2RGB)),round((i-first)*1000/fps))
                if not result.pose_landmarks:
                    raise RuntimeError('横向きの区間で選手を検出できませんでした。')
                alpha=np.uint8(np.clip(result.segmentation_masks[0].numpy_view().copy().squeeze(),0,1)*255)
                p=np.array([[landmark.x*512,landmark.y*512] for landmark in result.pose_landmarks[0]])
                hip=(p[23]+p[24])/2
                shoulder=(p[11]+p[12])/2
                torso=np.linalg.norm(hip-shoulder)
                foot=np.max(p[[27,28,29,30,31,32],1])
                samples.append((photo,alpha,hip,torso,foot,p[[29,30,31,32]]))
    finally:
        cap.release()
    if len(samples)<6:
        raise RuntimeError('走りの周期が短すぎます。')
    hips=np.array([s[2] for s in samples])
    torsos=gaussian_filter1d(np.array([s[3] for s in samples]),1.3)
    scales=100/np.maximum(torsos,15)
    foot_offsets=np.array([(s[4]-s[2][1])*scales[i] for i,s in enumerate(samples)])
    ground_offset=float(np.quantile(foot_offsets,.9))
    cut=[]
    for i,(photo,alpha,hip,_,_,_) in enumerate(samples):
        scale=scales[i]
        hip_y=440-ground_offset
        matrix=np.float32([[scale,0,256-scale*hips[i,0]],[0,scale,hip_y-scale*hips[i,1]]])
        alpha=np.clip((alpha.astype(np.float32)/255-.15)/.7,0,1)
        rgba=np.dstack([photo.astype(np.float32)*alpha[:,:,None],alpha*255])
        if compact:
            matrix*=.5
            cut.append(np.uint8(np.clip(cv2.warpAffine(rgba,matrix,(256,270),flags=cv2.INTER_LINEAR),0,255)))
        else:
            cut.append(cv2.warpAffine(rgba,matrix,(512,540),flags=cv2.INTER_LINEAR))
    # During ground contact, the foot travels backward relative to a tracking
    # camera. Its speed provides the background scroll rate in screen pixels.
    feet=np.array([(s[5]-s[2])*scales[i] for i,s in enumerate(samples)])
    velocities=np.diff(feet[:,:,0],axis=0)*fps
    stance=(feet[:-1,:,1]>ground_offset-24)&(feet[1:,:,1]>ground_offset-24)
    contact=-velocities[stance&(velocities<0)]
    speed=float(np.clip(np.median(contact),250,1100)) if len(contact) else 600.
    return cut,speed


def interpolate_pair(a,b,forward,backward,t,grid_x,grid_y):
    def inverse_warp(image,motion,amount):
        x=grid_x-motion[:,:,0]*amount
        y=grid_y-motion[:,:,1]*amount
        for _ in range(2):
            sampled=cv2.remap(motion,x,y,cv2.INTER_LINEAR)
            x=grid_x-sampled[:,:,0]*amount
            y=grid_y-sampled[:,:,1]*amount
        return cv2.remap(image,x,y,cv2.INTER_LINEAR)
    first=inverse_warp(a,forward,t)
    second=inverse_warp(b,backward,1-t)
    # Blend only the overlapping foreground. In regions where a swinging arm
    # or foot occludes the other picture, use the nearer source silhouette.
    # This prevents transparent duplicate hands and shoes.
    primary,secondary,mix=(first,second,t) if t<=.5 else (second,first,1-t)
    opacity=np.clip(primary[:,:,3:4]/255,0,1)
    other_opacity=np.clip(secondary[:,:,3:4]/255,0,1)
    weight=mix*np.minimum(opacity,other_opacity)
    color=primary[:,:,:3]/np.maximum(opacity,.001)
    other_color=secondary[:,:,:3]/np.maximum(other_opacity,.001)
    color=(color*(1-weight)+other_color*weight)*opacity
    return np.concatenate([color,primary[:,:,3:4]],axis=2)


def prepare_cycle(source,boxes,first,last,fps,compact=False):
    cut,speed=cutouts(source,boxes,first,last,fps,compact=compact)
    cut[-1]=cut[0].copy()
    flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gray=[cv2.cvtColor(np.uint8(np.clip(c[:,:,:3].astype(np.float32)+(255-c[:,:,3:4].astype(np.float32))*.25,0,255)),cv2.COLOR_BGR2GRAY) for c in cut]
    flows=[(flow.calc(gray[i],gray[i+1],None),flow.calc(gray[i+1],gray[i],None)) for i in range(len(cut)-1)]
    return cut,flows,speed


def render_cycle(source,boxes,first,last,fps):
    cut,flows,speed=prepare_cycle(source,boxes,first,last,fps,compact=True)
    gx,gy=np.meshgrid(np.arange(256,dtype=np.float32),np.arange(270,dtype=np.float32))
    rendered=[]
    frame_count=max(2,round((last-first)*60/fps))
    for i in range(frame_count):
        phase=i*(last-first)/frame_count
        j=min(len(flows)-1,int(phase))
        rgba=interpolate_pair(cut[j],cut[j+1],*flows[j],phase-j,gx,gy)
        rendered.append(np.uint8(np.clip(rgba,0,255)))
    return rendered,speed


def find_cycle(source,boxes,progress,hint=None):
    cap=cv2.VideoCapture(str(source)); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=cap.get(cv2.CAP_PROP_FPS) or 30; cap.release()
    window=None if hint is None else (max(0,hint-round(2.5*fps)),min(count,hint+round(2.5*fps)+1))
    poses,fps=estimate(source,boxes,progress,window)
    try:
        first,last=select_cycle(poses,fps,boxes,hint)
    except (RuntimeError,ValueError):
        if window is None or window==(0,count):
            raise
        poses,fps=estimate(source,boxes,progress)
        first,last=select_cycle(poses,fps,boxes,hint)
    return first,last,fps,count


def seamless_track(background,foot):
    bh,bw=background.shape[:2]
    zoom=max(960/bw,540/bh)*1.65
    enlarged=cv2.resize(background,(round(bw*zoom),round(bh*zoom)),interpolation=cv2.INTER_CUBIC)
    y=int(np.clip(foot*zoom-365,0,enlarged.shape[0]-540))
    strip=enlarged[y:y+540].copy()
    overlap=min(160,strip.shape[1]//5)
    # Cosine crossfade at the tile boundary avoids the jump and duplicated
    # mirrored lane markings of the earlier scrolling background.
    weight=(.5-.5*np.cos(np.linspace(0,np.pi,overlap)))[None,:,None]
    blended=(strip[:,-overlap:]*(1-weight)+strip[:,:overlap]*weight).astype(np.uint8)
    tile=np.concatenate([strip[:,overlap:-overlap],blended],axis=1)
    return tile


def scroll_track(tile,x):
    width=tile.shape[1]
    x=float(x%width)
    repeats=int(np.ceil((960+width)/width))
    panorama=np.tile(tile,(1,repeats,1))
    return cv2.warpAffine(panorama,np.float32([[1,0,-x],[0,1,0]]),SIZE,
                          flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def generate_natural(source,destination,boxes=None,progress=lambda _:None,hint=None):
    first,last,fps,count=find_cycle(source,boxes,lambda value:progress(value*.5),hint)
    center=(first+last)//2
    _,_,_,background,original_points=reference_image(source,center,None if boxes is None else boxes[center],boxes)
    cycle,speed=render_cycle(source,boxes,first,last,fps)
    foot=max(original_points[j,1] for j in (27,28,29,30,31,32))
    tile=seamless_track(background,foot)
    output_fps=60
    n=round(count*output_fps/fps)
    with tempfile.TemporaryDirectory() as folder:
        temporary=str(Path(folder)/'natural.mp4')
        writer=cv2.VideoWriter(temporary,cv2.VideoWriter_fourcc(*'mp4v'),output_fps,SIZE)
        if not writer.isOpened():
            raise RuntimeError('MP4を作成できませんでした。')
        try:
            for i in range(n):
                rgba=cv2.resize(cycle[i%len(cycle)],(512,540),interpolation=cv2.INTER_LINEAR).astype(np.float32)
                frame=scroll_track(tile,speed*i/output_fps)
                shadow=np.zeros((540,960),np.uint8)
                cv2.ellipse(shadow,(480,444),(58,5),0,0,360,48,-1,cv2.LINE_AA)
                shadow=cv2.GaussianBlur(shadow,(0,0),4)
                frame[:]=(frame*(1-shadow[:,:,None]/255)).astype(np.uint8)
                alpha=np.clip(rgba[:,:,3:4]/255,0,1)
                frame[:,224:736]=np.clip(frame[:,224:736]*(1-alpha)+rgba[:,:,:3],0,255).astype(np.uint8)
                cv2.putText(frame,'AI SIDE VIEW / REPEATED GAIT', (22,32),cv2.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),2,cv2.LINE_AA)
                writer.write(frame)
                if i%10==0:
                    progress(55+43*(i+1)/n)
        finally:
            writer.release()
        if shutil.which('ffmpeg'):
            result=subprocess.run(['ffmpeg','-y','-loglevel','error','-i',temporary,'-i',str(source),'-map','0:v:0','-map','1:a:0?', '-c:v','libx264','-pix_fmt','yuv420p','-crf','19','-c:a','aac','-movflags','+faststart',str(destination)],capture_output=True)
            if result.returncode:
                raise RuntimeError(result.stderr.decode(errors='replace'))
        else:
            shutil.copyfile(temporary,destination)
    progress(100)
    return first,last
