"""Video framing used by the browser application."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from race_view import group_reframe, union_boxes
from web_encoder import video_encoder


def interpolate(anchors,count):
    indices=sorted(anchors)
    values=np.asarray([anchors[i] for i in indices],dtype=float)
    result=np.column_stack([np.interp(np.arange(count),indices,values[:,col]) for col in range(4)])
    for col in range(4):
        result[:,col]=np.convolve(np.pad(result[:,col],3,mode='edge'),np.ones(7)/7,mode='valid')
    return result


def export_broadcast(source,destination,paths,progress,quality='fast'):
    cap=cv2.VideoCapture(str(source))
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps=cap.get(cv2.CAP_PROP_FPS) or 30
    bounds=union_boxes(paths)
    out_fps=min(fps,30) if quality=='fast' else fps
    next_frame=0
    try:
        with video_encoder(destination,source,out_fps,quality) as write:
            for i in range(count):
                ok,frame=cap.read()
                if not ok:
                    break
                if i+0.01<next_frame:continue
                next_frame+=fps/out_fps
                write(group_reframe(frame,bounds[min(i,len(bounds)-1)],.72))
                if i%10==0:
                    progress(90*(i+1)/count)
    finally:
        cap.release()
    progress(100)
