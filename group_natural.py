"""Compose a race from independently selected side-view gait cycles."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from natural_side import find_cycle, render_cycle, seamless_track, scroll_track
from photo_side import repair_background
from race_view import MAX_RUNNERS, union_boxes
from side_view import SIZE


def group_positions(paths,reference):
    values=np.asarray(paths,dtype=float)
    x=values[:,:,0]+values[:,:,2]/2
    feet=values[:,:,1]+values[:,:,3]
    heights=np.maximum(values[:,:,3],1)
    bounds=union_boxes(values)
    center=bounds[:,0]+bounds[:,2]/2
    zoom=np.minimum(800/np.maximum(bounds[:,2],1),215/np.maximum(np.median(heights,axis=0),1))
    zoom=gaussian_filter1d(zoom,2,mode='nearest')
    xout=480+(x-center[None,:])*zoom[None,:]
    # Lane order is based on the athletes' foot positions in the reference
    # image. The stable depth offset avoids artificial lane swapping.
    lane=feet[:,reference]
    lane=lane-np.median(lane)
    lane_scale=min(1,110/max(np.ptp(lane),1))
    ground=420+lane*lane_scale
    scale=np.clip(heights*zoom[None,:]/330,.18,1.15)
    return xout,ground,scale


def place_runner(frame,rgba,x,ground,scale):
    # Render the cutout directly into the final camera coordinates.
    source_scale=rgba.shape[1]/512
    render_scale=scale/source_scale
    matrix=np.float32([[render_scale,0,x-256*scale],[0,render_scale,ground-440*scale]])
    warped=cv2.warpAffine(rgba,matrix,SIZE,flags=cv2.INTER_LINEAR)
    alpha=np.clip(warped[:,:,3:4]/255,0,1)
    frame[:]=np.clip(frame*(1-alpha)+warped[:,:,:3],0,255).astype(np.uint8)


def generate_group_natural(source,destination,paths,progress=lambda _:None,hint=None):
    with tempfile.TemporaryDirectory() as cache:
        return _generate_group(source,destination,paths,progress,hint,Path(cache))


def _generate_group(source,destination,paths,progress,hint,cache):
    if not 2<=len(paths)<=MAX_RUNNERS:
        raise ValueError('2～8人の選手を指定してください。')
    count=min(len(path) for path in paths)
    paths=[np.asarray(path[:count],dtype=float) for path in paths]
    cycles=[]
    for i,path in enumerate(paths):
        try:
            first,last,fps,_=find_cycle(source,path,lambda p,i=i:progress((i+p/100)/len(paths)*56),hint)
            frames,speed=render_cycle(source,path,first,last,fps)
            filename=cache/f'runner-{i}.npy'
            np.save(filename,np.asarray(frames,dtype=np.uint8))
            del frames
            cycle=np.load(filename,mmap_mode='r')
        except Exception as error:
            raise RuntimeError(f'選手 {i+1} の横向きの動きを生成できませんでした。位置を囲み直してください。\n{error}') from error
        cycles.append((first,last,cycle,speed))
        progress((i+1)/len(paths)*56)
    reference=int(np.clip(round(np.median([(a+b)/2 for a,b,*_ in cycles])),0,count-1))
    cap=cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_POS_FRAMES,reference)
    ok,original=cap.read()
    cap.release()
    if not ok:
        raise RuntimeError('背景の参考フレームを開けませんでした。')
    mask=np.zeros(original.shape[:2],np.uint8)
    for path in paths:
        x,y,w,h=path[reference]
        cv2.rectangle(mask,(round(x-15),round(y-15)),(round(x+w+15),round(y+h+15)),255,-1)
    background=repair_background(source,reference,original,mask,union_boxes(paths))
    foot=float(np.median([path[reference,1]+path[reference,3] for path in paths]))
    tile=seamless_track(background,foot)
    xout,ground,scale=group_positions(paths,reference)
    depth_order=np.argsort(ground)
    speed=float(np.median([c[3] for c in cycles]))*float(np.median(scale))
    output_fps=60
    n=round(count*output_fps/fps)
    with tempfile.TemporaryDirectory() as folder:
        temporary=str(Path(folder)/'race.mp4')
        writer=cv2.VideoWriter(temporary,cv2.VideoWriter_fourcc(*'mp4v'),output_fps,SIZE)
        if not writer.isOpened():
            raise RuntimeError('MP4を作成できませんでした。')
        try:
            for i in range(n):
                frame=scroll_track(tile,speed*i/output_fps)
                source_index=min(count-1,i*fps/output_fps)
                left=int(source_index)
                right=min(count-1,left+1)
                blend=source_index-left
                for k in depth_order:
                    first,last,cycle,_=cycles[k]
                    j=round((source_index-first)*len(cycle)/(last-first))%len(cycle)
                    rgba=cycle[j].astype(np.float32)
                    x=xout[k,left]*(1-blend)+xout[k,right]*blend
                    s=scale[k,left]*(1-blend)+scale[k,right]*blend
                    place_runner(frame,rgba,x,ground[k],s)
                cv2.putText(frame,f'AI RACE SIDE VIEW / {len(paths)} RUNNERS',(22,32),
                            cv2.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),2,cv2.LINE_AA)
                writer.write(frame)
                if i%5==0:
                    progress(56+42*(i+1)/n)
        finally:
            writer.release()
        if shutil.which('ffmpeg'):
            result=subprocess.run(['ffmpeg','-y','-loglevel','error','-i',temporary,'-i',str(source),
                '-map','0:v:0','-map','1:a:0?','-c:v','libx264','-pix_fmt','yuv420p','-crf','19',
                '-c:a','aac','-movflags','+faststart',str(destination)],capture_output=True)
            if result.returncode:
                raise RuntimeError(result.stderr.decode(errors='replace'))
        else:
            shutil.copyfile(temporary,destination)
    progress(100)
    return len(cycles)
