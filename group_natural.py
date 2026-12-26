"""Compose a race from independently selected side-view gait cycles."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from natural_side import build_cycle, seamless_track, track_scroller
from photo_side import repair_background
from race_view import MAX_RUNNERS, union_boxes
from side_view import SIZE
from web_encoder import video_encoder, output_size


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
    ratio=frame.shape[1]/SIZE[0]
    matrix=np.float32([[render_scale,0,x-256*scale],[0,render_scale,ground-440*scale]])*ratio
    render_scale*=ratio
    sx,sy,sw,sh=cv2.boundingRect((rgba[:,:,3]>3).astype(np.uint8))
    if not sw or not sh:return
    left=max(0,int(sx*render_scale+matrix[0,2])-2); top=max(0,int(sy*render_scale+matrix[1,2])-2)
    right=min(frame.shape[1],int((sx+sw)*render_scale+matrix[0,2])+3); bottom=min(frame.shape[0],int((sy+sh)*render_scale+matrix[1,2])+3)
    if right<=left or bottom<=top:return
    matrix[:,2]-=[left,top]
    warped=cv2.warpAffine(rgba,matrix,(right-left,bottom-top),flags=cv2.INTER_LINEAR)
    area=frame[top:bottom,left:right]
    inverse=cv2.cvtColor(255-warped[:,:,3],cv2.COLOR_GRAY2BGR)
    area[:]=cv2.add(cv2.multiply(area,inverse,scale=1/255),warped[:,:,:3])


def generate_group_natural(source,destination,paths,progress=lambda _:None,hint=None,quality='fast',section=None):
    with tempfile.TemporaryDirectory() as cache:
        return _generate_group(source,destination,paths,progress,hint,Path(cache),quality,section)


def _generate_group(source,destination,paths,progress,hint,cache,quality,section):
    if not 2<=len(paths)<=MAX_RUNNERS:
        raise ValueError('2～8人の選手を指定してください。')
    count=min(len(path) for path in paths)
    paths=[np.asarray(path[:count],dtype=float) for path in paths]
    cycles=[]
    output_fps=30 if quality=='fast' else 60
    for i,path in enumerate(paths):
        try:
            first,last,fps,_,frames,speed=build_cycle(source,path,lambda p,i=i:progress((i+p/100)/len(paths)*56),hint,quality,restore_frames=len(paths)<=2,section=section)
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
    scroller=track_scroller(tile,output_size(quality))
    xout,ground,scale=group_positions(paths,reference)
    depth_order=np.argsort(ground)
    speed=float(np.median([c[3] for c in cycles]))*float(np.median(scale))
    n=round(count*output_fps/fps)
    with video_encoder(destination,source,output_fps,quality) as write:
            for i in range(n):
                frame=scroller(speed*i/output_fps)
                source_index=min(count-1,i*fps/output_fps)
                left=int(source_index)
                right=min(count-1,left+1)
                blend=source_index-left
                for k in depth_order:
                    first,last,cycle,_=cycles[k]
                    j=(i-round(first*output_fps/fps))%len(cycle) if section else round((source_index-first)*len(cycle)/(last-first))%len(cycle)
                    rgba=cycle[j]
                    x=xout[k,left]*(1-blend)+xout[k,right]*blend
                    s=scale[k,left]*(1-blend)+scale[k,right]*blend
                    place_runner(frame,rgba,x,ground[k],s)
                cv2.putText(frame,f'AI RACE SIDE VIEW / {len(paths)} RUNNERS',(22,32),
                            cv2.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),2,cv2.LINE_AA)
                write(frame)
                if i%5==0:
                    progress(56+42*(i+1)/n)
    progress(100)
    return len(cycles)
