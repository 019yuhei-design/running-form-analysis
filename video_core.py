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


def camera_path(paths,width,height,fps,size):
    """Smooth the camera in source coordinates without blending video frames."""
    bounds=union_boxes(paths)
    centers=bounds[:,:2]+bounds[:,2:]/2
    centers=median_filter(centers,size=(3,1),mode='nearest')
    centers=gaussian_filter1d(centers,max(1,fps*.17),axis=0,mode='nearest')
    ow,oh=size
    minimum=max(ow/width,oh/height)
    target=np.minimum(ow*.84/np.maximum(bounds[:,2],1),oh*.65/np.maximum(bounds[:,3],1))
    zoom=np.clip(target,minimum,minimum*1.7)
    zoom=gaussian_filter1d(zoom,max(1,fps*.38),mode='nearest')
    # Stay inside the original picture and avoid hard stops at its edges.
    half=np.array([ow,oh])/(2*zoom[:,None])
    limit=np.array([width,height])-half
    centers=np.clip(centers,half,limit)
    centers=gaussian_filter1d(centers,max(1,fps*.08),axis=0,mode='nearest')
    centers=np.clip(centers,half,limit)
    return np.column_stack((centers,zoom))


def export_broadcast(source,destination,paths,progress,quality='fast'):
    cap=cv2.VideoCapture(str(source))
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps=cap.get(cv2.CAP_PROP_FPS) or 30
    size=output_size(quality)
    camera=camera_path(paths,cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT),fps,size)
    out_fps=min(fps,30 if quality=='fast' else 60)
    next_frame=0
    try:
        with video_encoder(destination,source,out_fps,quality) as write:
            for i in range(count):
                ok,frame=cap.read()
                if not ok:
                    break
                if i+0.01<next_frame:continue
                next_frame+=fps/out_fps
                cx,cy,scale=camera[min(i,len(camera)-1)]
                transform=np.float32([[scale,0,size[0]/2-scale*cx],[0,scale,size[1]/2-scale*cy]])
                write(cv2.warpAffine(frame,transform,size,flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
                if i%10==0:
                    progress(90*(i+1)/count)
    finally:
        cap.release()
    progress(100)
