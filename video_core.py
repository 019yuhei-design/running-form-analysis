"""Video framing used by the browser application."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from race_view import group_reframe, union_boxes


def interpolate(anchors,count):
    indices=sorted(anchors)
    values=np.asarray([anchors[i] for i in indices],dtype=float)
    result=np.column_stack([np.interp(np.arange(count),indices,values[:,col]) for col in range(4)])
    for col in range(4):
        result[:,col]=np.convolve(np.pad(result[:,col],3,mode='edge'),np.ones(7)/7,mode='valid')
    return result


def export_broadcast(source,destination,paths,progress):
    cap=cv2.VideoCapture(str(source))
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps=cap.get(cv2.CAP_PROP_FPS) or 30
    bounds=union_boxes(paths)
    with tempfile.TemporaryDirectory() as directory:
        raw=Path(directory)/'video.mp4'
        writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),fps,(960,540))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError('動画を書き出せませんでした。')
        try:
            for i in range(count):
                ok,frame=cap.read()
                if not ok:
                    break
                writer.write(group_reframe(frame,bounds[min(i,len(bounds)-1)],.72))
                if i%10==0:
                    progress(90*(i+1)/count)
        finally:
            writer.release()
            cap.release()
        ffmpeg=shutil.which('ffmpeg')
        if not ffmpeg:
            raise RuntimeError('MP4変換用のFFmpegが見つかりません。')
        result=subprocess.run([ffmpeg,'-y','-loglevel','error','-i',str(raw),'-i',str(source),
            '-map','0:v:0','-map','1:a:0?','-c:v','libx264','-pix_fmt','yuv420p','-crf','20',
            '-c:a','aac','-movflags','+faststart',str(destination)],capture_output=True)
        if result.returncode:
            raise RuntimeError('MP4への変換が失敗しました。')
    progress(100)
