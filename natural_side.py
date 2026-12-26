"""Generate a continuous side-follow shot using an actual side-view gait cycle."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import mediapipe as mp
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from mediapipe.tasks.python import BaseOptions, vision

from side_view import MODEL, SIZE, estimate, prepare, region, pose_inside_region
from photo_side import reference_image
from web_encoder import video_encoder, output_size


def select_cycle(poses, fps):
    plane, _, _, valid=prepare(poses,fps)
    joints=[11,12,13,14,15,16,23,24,25,26,27,28,31,32]
    points=plane[:,joints]
    points-=points[:,6:8].mean(axis=1,keepdims=True)
    side=np.zeros(len(poses))
    yaw=np.zeros(len(poses))
    visibility=np.zeros(len(poses))
    for i,pose in enumerate(poses):
        if pose is not None:
            p,vis=pose
            lateral=(p[12]-p[11])+(p[24]-p[23])
            span=max(np.linalg.norm(lateral[[0,2]]),.001)
            side[i]=lateral[2]/span
            yaw[i]=lateral[0]/span
            visibility[i]=float(np.mean(vis[[11,12,23,24,25,26,27,28,31,32]]))
    detected=np.array([i for i,p in enumerate(poses) if p is not None])
    side=np.interp(np.arange(len(side)),detected,side[detected])
    visibility=np.interp(np.arange(len(visibility)),detected,visibility[detected])
    yaw=np.interp(np.arange(len(yaw)),detected,yaw[detected])
    # Estimate the camera angle over several frames to avoid choosing a
    # single noisy pose as the closest side view.
    angle=gaussian_filter1d(yaw,max(1,fps*.08))
    profile_cost=np.abs(angle)+.35*gaussian_filter1d(np.abs(yaw),max(1,fps*.08))
    profile_cost+=.25*(1-visibility)
    eligible=detected[(np.abs(side[detected])>=.55)&(visibility[detected]>=.28)]
    if not len(eligible):
        raise RuntimeError('真横から映った走りの周期を検出できませんでした。')
    candidates=[]
    for first in detected:
        endpoints=detected[(detected-first>=max(5,round(fps*.40)))&(detected-first<=round(fps*1.05))]
        for last in endpoints:
            if not valid[first:last+1].all():
                continue
            section=side[first:last+1]
            # A signed score prevents a window that crosses from the front
            # to the back of the athlete from appearing to be a good side shot.
            profile=abs(float(np.mean(section)))
            if profile<.55:
                continue
            clear=float(np.quantile(visibility[first:last+1],.2))
            if clear<.28:
                continue
            usable=eligible[(eligible>=first)&(eligible<=last)]
            if not len(usable):continue
            peak=usable[np.argmin(profile_cost[usable])]
            error=np.sqrt(np.mean((points[first]-points[last])**2))/100
            turn=abs(angle[first]-angle[last])
            center_error=abs((first+last)/2-peak)/fps
            sideways=float(np.mean(profile_cost[first:last+1]))
            score=1.45*error+1.1*sideways+.7*turn+.65*center_error+.4*(1-clear)
            candidates.append((profile_cost[peak],score,first,last))
    if not candidates:
        raise RuntimeError('真横から映った走りの周期を検出できませんでした。')
    _,_,first,last=min(candidates)
    return first,last


def isolate_runner(alpha, points):
    """Restrict the segmentation to the selected body and its limbs."""
    hip=points[[23,24]].mean(axis=0)
    shoulder=points[[11,12]].mean(axis=0)
    torso=float(np.linalg.norm(hip-shoulder))
    if torso<12:return alpha
    support=np.zeros_like(alpha)
    joints=np.rint(points).astype(np.int32)
    for chain,radius in [((11,13,15,19),.24),((12,14,16,20),.24),
                         ((23,25,27,29,31),.29),((24,26,28,30,32),.29),
                         ((11,12,24,23,11),.34)]:
        cv2.polylines(support,[joints[list(chain)]],False,255,max(3,round(2*torso*radius)))
    cv2.line(support,tuple(np.rint(hip).astype(int)),tuple(np.rint(shoulder).astype(int)),255,round(torso*.94))
    cv2.circle(support,tuple(joints[0]),round(torso*.56),255,-1)
    cv2.line(support,tuple(joints[0]),tuple(np.rint(shoulder).astype(int)),255,round(torso*.64))
    clipped=cv2.bitwise_and(alpha,support)
    # Small detached patches such as a second head should never be copied.
    count,labels,stats,_=cv2.connectedComponentsWithStats((clipped>38).astype(np.uint8))
    keep=np.zeros(count,dtype=bool)
    for x,y in joints[[0,11,12,13,14,15,16,23,24,25,26,27,28,31,32]]:
        r=max(2,round(torso*.09))
        patch=labels[max(0,y-r):max(0,y+r+1),max(0,x-r):max(0,x+r+1)]
        keep[np.unique(patch)]=True
    keep[0]=False
    keep &= stats[:,cv2.CC_STAT_AREA]>=max(8,torso**2*.003)
    return np.where(keep[labels],clipped,0).astype(np.uint8)


def cutouts(source,boxes,first,last,fps,compact=False,sample_rate=18):
    cap=cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    options=vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,output_segmentation_masks=True,
        min_pose_detection_confidence=.35,min_pose_presence_confidence=.35)
    samples=[]
    indices=set(np.round(np.linspace(first,last,max(6,round((last-first)*min(sample_rate,fps)/fps)+1))).astype(int))
    try:
        with vision.PoseLandmarker.create_from_options(options) as detector:
            for i in range(first,last+1):
                ok,frame=cap.read()
                if not ok:
                    break
                if i not in indices:
                    continue
                photo=region(frame,boxes[i]) if boxes is not None else cv2.resize(frame,(512,512))
                result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                    data=cv2.cvtColor(photo,cv2.COLOR_BGR2RGB)),round((i-first)*1000/fps))
                if not result.pose_landmarks or not result.segmentation_masks:
                    continue
                if not pose_inside_region(result.pose_landmarks[0],None if boxes is None else boxes[i]):
                    continue
                alpha=np.uint8(np.clip(result.segmentation_masks[0].numpy_view().copy().squeeze(),0,1)*255)
                p=np.array([[landmark.x*512,landmark.y*512] for landmark in result.pose_landmarks[0]])
                hip=(p[23]+p[24])/2
                shoulder=(p[11]+p[12])/2
                torso=np.linalg.norm(hip-shoulder)
                foot=np.max(p[[27,28,29,30,31,32],1])
                facing=p[0,0]-np.mean(p[[7,8],0])
                samples.append((photo,isolate_runner(alpha,p),hip,torso,foot,p[[29,30,31,32]],facing))
    finally:
        cap.release()
    return finish_cutouts(samples,first,last,fps,compact)


def finish_cutouts(samples,first,last,fps,compact):
    if len(samples)<6:
        raise RuntimeError('走りの周期が短すぎます。')
    hips=np.array([s[2] for s in samples])
    torsos=gaussian_filter1d(np.array([s[3] for s in samples]),1.3)
    scales=100/np.maximum(torsos,15)
    foot_offsets=np.array([(s[4]-s[2][1])*scales[i] for i,s in enumerate(samples)])
    ground_offset=float(np.quantile(foot_offsets,.9))
    support=gaussian_filter1d(maximum_filter1d(foot_offsets,size=3,mode='nearest'),1.0)
    cut=[]
    for i,(photo,alpha,hip,_,_,_,_) in enumerate(samples):
        scale=scales[i]
        hip_y=440-ground_offset-np.clip(support[i]-ground_offset,-12,12)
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
    velocities=np.diff(feet[:,:,0],axis=0)*fps*(len(samples)-1)/max(1,last-first)
    stance=(feet[:-1,:,1]>ground_offset-24)&(feet[1:,:,1]>ground_offset-24)
    facing=float(np.median([s[6] for s in samples]))
    contact=velocities[stance]
    # A left-running athlete has the opposite ground-relative foot velocity.
    # Use the head direction when reliable, and stance velocity otherwise.
    direction=1. if facing>=0 else -1.
    if abs(facing)<2 and len(contact):direction=-1. if np.median(contact)>0 else 1.
    travel=-velocities*direction
    speeds=travel[stance&(travel>0)]
    speed=direction*(float(np.clip(np.median(speeds),250,1100)) if len(speeds) else 600.)
    return cut,speed


def interpolate_pair(a,b,forward,backward,t,grid_x,grid_y):
    t=float(t)
    def inverse_warp(image,motion,amount):
        amount=np.float32(amount)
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


def prepare_cycle(source,boxes,first,last,fps,compact=False,sample_rate=18,cached=None):
    if cached is None:
        cut,speed=cutouts(source,boxes,first,last,fps,compact=compact,sample_rate=sample_rate)
    else:
        cut,speed=finish_cutouts(cached,first,last,fps,compact)
    # Keep the last real image and interpolate the transition to the first.
    # Replacing the endpoint used to introduce a sudden broken stride.
    cut.append(cut[0].copy())
    flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST if sample_rate<=15 else cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    gray=[cv2.cvtColor(np.uint8(np.clip(c[:,:,:3].astype(np.float32)+(255-c[:,:,3:4].astype(np.float32))*.25,0,255)),cv2.COLOR_BGR2GRAY) for c in cut]
    return cut,gray,flow,speed


def render_cycle(source,boxes,first,last,fps,output_fps=30,cached=None,sample_indices=None,matched_end=False):
    cut,gray,flow,speed=prepare_cycle(source,boxes,first,last,fps,compact=True,sample_rate=15 if output_fps==30 else 30,cached=cached)
    gx,gy=np.meshgrid(np.arange(256,dtype=np.float32),np.arange(270,dtype=np.float32))
    rendered=[]
    positions=(np.asarray(sample_indices,dtype=float)-first)/fps if sample_indices is not None else np.linspace(0,(last-first)/fps,len(cut)-1)
    if matched_end:
        # The final frame already matches the first in stride phase.
        # Use one transition into the first frame, without pausing on both.
        cut[-2]=cut[-1]
        gray[-2]=gray[-1]
    else:
        positions=np.r_[positions,positions[-1]+max(1/fps,float(np.median(np.diff(positions))))]
    frame_count=max(2,round(positions[-1]*output_fps))
    previous=-1;forward=backward=None
    for i in range(frame_count):
        time=i*positions[-1]/frame_count
        j=min(len(positions)-2,max(0,np.searchsorted(positions,time,side='right')-1))
        phase=(time-positions[j])/max(.001,positions[j+1]-positions[j])
        # Preserve each genuine camera frame. Optical flow is needed only
        # for the newly inserted frames, saving work and avoiding needless
        # deformation of already correct images.
        if phase<.08:
            rgba=cut[j]
        elif phase>.92:
            rgba=cut[j+1]
        else:
            if previous!=j:
                forward=flow.calc(gray[j],gray[j+1],None);backward=flow.calc(gray[j+1],gray[j],None);previous=j
                if matched_end:
                    # Keep the head and torso intact when the flow follows a
                    # passing arm. Limit motion there to a rigid translation.
                    for motion in (forward,backward):
                        torso=motion[75:115,114:142]
                        movement=np.clip(np.median(torso,axis=(0,1)),-3,3)
                        motion[:75]=movement
                        np.clip(motion,-22,22,out=motion)
            rgba=interpolate_pair(cut[j],cut[j+1],forward,backward,phase,gx,gy)
        rendered.append(np.uint8(np.clip(rgba,0,255)))
    return rendered,speed


def find_cycle(source,boxes,progress,hint=None,quality='fast'):
    cap=cv2.VideoCapture(str(source)); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps=cap.get(cv2.CAP_PROP_FPS) or 30; cap.release()
    radius=1.8 if quality=='fast' else 2.5
    window=None if hint is None else (max(0,hint-round(radius*fps)),min(count,hint+round(radius*fps)+1))
    sample_rate=15 if quality=='fast' else 30
    poses,fps=estimate(source,boxes,progress,window,sample_rate)
    try:
        first,last=select_cycle(poses,fps)
    except (RuntimeError,ValueError):
        if window is None or window==(0,count):
            raise
        if quality=='fast':
            raise RuntimeError('横から映っている場面で選手を選び直してください。')
        poses,fps=estimate(source,boxes,progress,sample_rate=sample_rate)
        first,last=select_cycle(poses,fps)
    return first,last,fps,count


def restore_camera_frames(source,boxes,samples,first,last,fps):
    """Fill the gaps between AI masks using the real intervening photographs.

    Pose inference remains at 15fps, while the extracted foreground retains
    up to 30 real camera frames per second before 60fps interpolation.
    """
    keys=[i for i in sorted(samples) if first<=i<=last]
    target_count=max(2,round((last-first)*min(fps,30)/fps)+1)
    wanted=set(np.round(np.linspace(first,last,target_count)).astype(int))
    wanted.update(keys)
    result={i:samples[i] for i in keys}
    flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    grid_x,grid_y=np.meshgrid(np.arange(256,dtype=np.float32),np.arange(256,dtype=np.float32))
    gray_cache={i:cv2.resize(cv2.cvtColor(samples[i][0],cv2.COLOR_BGR2GRAY),(256,256)) for i in keys}
    mask_cache={i:cv2.resize(samples[i][1],(256,256),interpolation=cv2.INTER_AREA) for i in keys}
    cap=cv2.VideoCapture(str(source));cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    try:
        for index in range(first,last+1):
            ok,frame=cap.read()
            if not ok:break
            if index not in wanted or index in result:continue
            position=np.searchsorted(keys,index)
            if position==0 or position==len(keys):continue
            before,after=keys[position-1],keys[position]
            if (after-before)/fps>.20:continue
            fraction=(index-before)/(after-before)
            photo=region(frame,boxes[index]) if boxes is not None else cv2.resize(frame,(512,512))
            gray=cv2.resize(cv2.cvtColor(photo,cv2.COLOR_BGR2GRAY),(256,256))
            masks=[];errors=[]
            for key in (before,after):
                motion=flow.calc(gray,gray_cache[key],None)
                map_x=grid_x+motion[:,:,0];map_y=grid_y+motion[:,:,1]
                mask=cv2.remap(mask_cache[key],map_x,map_y,cv2.INTER_LINEAR)
                aligned=cv2.remap(gray_cache[key],map_x,map_y,cv2.INTER_LINEAR)
                foreground=mask>128
                error=float(np.mean(cv2.absdiff(gray,aligned)[foreground])) if foreground.any() else 255.
                masks.append(mask);errors.append(error)
            # A whole silhouette from the better aligned neighbour is safer
            # than averaging two conflicting arms or legs into ghosts.
            primary=int(errors[1]+(1-fraction)*8<errors[0]+fraction*8)
            best=masks[primary];other=masks[1-primary]
            foreground=best>128;other_foreground=other>128
            agreement=np.count_nonzero(foreground&other_foreground)/max(1,np.count_nonzero(foreground|other_foreground))
            if errors[primary]>24 or agreement<.52:
                # An unreliable propagated mask is more distracting than a
                # normal motion-interpolated frame. Omit that photograph.
                continue
            mixed=cv2.addWeighted(best,.8,other,.2,0)
            mask=np.where((best>32)&(other>32),mixed,best).astype(np.uint8)
            alpha=cv2.resize(mask,(512,512),interpolation=cv2.INTER_LINEAR)
            a,b=samples[before],samples[after]
            geometry=[a[j]*(1-fraction)+b[j]*fraction for j in range(2,len(a))]
            result[index]=(photo,alpha,*geometry)
    finally:cap.release()
    indices=sorted(result)
    return indices,[result[i] for i in indices]


def profile_loop(samples,fps):
    """Match stride phase within the continuous side-on section."""
    keys=sorted(samples)
    if len(keys)<6:raise ValueError('横向きの走りを十分に検出できませんでした。')
    joints=[0,11,12,13,14,15,16,23,24,25,26,27,28,31,32]
    points={}
    for i in keys:
        p=samples[i][7]
        points[i]=(p[joints]-samples[i][2])/max(1,samples[i][3])
    choices=[]
    for a,i in enumerate(keys):
        for b,j in enumerate(keys[a+1:],a+1):
            duration=(j-i)/fps
            if duration<.40 or duration>2.6:continue
            if (j-i)*min(fps,30)/fps>1.25*(b-a+1):continue
            error=np.sqrt(np.mean((points[i]-points[j])**2))
            # Compare the direction of travel as well as the position of the feet.
            incoming=points[j]-points[keys[b-1]]
            outgoing=points[keys[a+1]]-points[i]
            velocity=np.sqrt(np.mean((incoming-outgoing)**2))
            score=error+.45*velocity-.23*duration
            choices.append((score,i,j))
    if not choices:raise ValueError('走りのつなぎ目を検出できませんでした。')
    _,first,last=min(choices)
    return first,last


def build_cycle(source,boxes,progress,hint,quality,restore_frames=True,section=None):
    """Find and extract a gait cycle in one inference pass."""
    if hint is None and section is None:
        first,last,fps,count=find_cycle(source,boxes,progress,hint,quality)
        cycle,speed=render_cycle(source,boxes,first,last,fps,30 if quality=='fast' else 60)
        return first,last,fps,count,cycle,speed
    cap=cv2.VideoCapture(str(source));fps=cap.get(cv2.CAP_PROP_FPS) or 30;count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    radius=1.8 if quality=='fast' else (1.75 if restore_frames else 1.25)
    start,end=section or (max(0,hint-round(radius*fps)),min(count,hint+round(radius*fps)+1))
    # 60fps output uses interpolation; pose estimation need not run 60 times
    # per second. Reusing masks avoids a second expensive inference pass.
    sample_rate=min(fps,30 if section else 15)
    sample_count=max(2,round((end-start)*sample_rate/fps))
    indices=set(np.round(np.linspace(start,end-1,sample_count)).astype(int))
    poses=[None]*count;samples={}
    cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    options=vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,output_segmentation_masks=True,
        min_pose_detection_confidence=.35,min_pose_presence_confidence=.35)
    try:
        with vision.PoseLandmarker.create_from_options(options) as detector:
            for index in range(start,end):
                ok,frame=cap.read()
                if not ok:break
                if index not in indices:continue
                photo=region(frame,boxes[index]) if boxes is not None else cv2.resize(frame,(512,512))
                result=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(photo,cv2.COLOR_BGR2RGB)),round(index*1000/fps))
                if result.pose_world_landmarks and result.pose_landmarks and result.segmentation_masks and pose_inside_region(result.pose_landmarks[0],None if boxes is None else boxes[index]):
                    world=result.pose_world_landmarks[0]
                    poses[index]=(np.array([[p.x,p.y,p.z] for p in world]),np.array([p.visibility for p in world]))
                    p=np.array([[landmark.x*512,landmark.y*512] for landmark in result.pose_landmarks[0]])
                    hip=(p[23]+p[24])/2;shoulder=(p[11]+p[12])/2
                    alpha=np.uint8(np.clip(result.segmentation_masks[0].numpy_view().copy().squeeze(),0,1)*255)
                    facing=p[0,0]-np.mean(p[[7,8],0])
                    samples[index]=(photo,isolate_runner(alpha,p),hip,np.linalg.norm(hip-shoulder),np.max(p[[27,28,29,30,31,32],1]),p[[29,30,31,32]],facing)
                    if section:samples[index]+= (p,)
                if index%5==0:progress(70*(index-start+1)/max(1,end-start))
    finally:cap.release()
    if section:
        first,last=profile_loop(samples,fps)
        sample_indices=[i for i in sorted(samples) if first<=i<=last]
        cached=[samples[i][:7] for i in sample_indices]
        del samples
        cycle,speed=render_cycle(source,boxes,first,last,fps,30 if quality=='fast' else 60,cached,sample_indices,matched_end=True)
        return first,last,fps,count,cycle,speed
    try:first,last=select_cycle(poses,fps)
    except (ValueError,RuntimeError) as exc:
        if quality=='smooth':
            first,last,fps,count=find_cycle(source,boxes,progress,hint,quality)
            cycle,speed=render_cycle(source,boxes,first,last,fps,60)
            return first,last,fps,count,cycle,speed
        raise RuntimeError('横から映っている場面で選手を選び直してください。') from exc
    sample_indices=[i for i in sorted(samples) if first<=i<=last]
    samples={i:samples[i] for i in sample_indices}
    cached=[samples[i] for i in sample_indices]
    if quality=='smooth' and restore_frames:
        progress(40)
        sample_indices,cached=restore_camera_frames(source,boxes,samples,first,last,fps)
    cycle,speed=render_cycle(source,boxes,first,last,fps,30 if quality=='fast' else 60,cached,sample_indices)
    return first,last,fps,count,cycle,speed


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


def track_scroller(tile,size=SIZE):
    """Create the repeating background once, and crop each moving view."""
    ratio=size[0]/SIZE[0]
    if size!=SIZE:
        tile=cv2.resize(tile,(max(2,round(tile.shape[1]*ratio)),size[1]),interpolation=cv2.INTER_AREA)
    width=tile.shape[1]
    repeats=int(np.ceil((size[0]+width)/width))
    panorama=np.tile(tile,(1,repeats,1))
    def render(x):
        return cv2.warpAffine(panorama,np.float32([[1,0,-float(x*ratio%width)],[0,1,0]]),size,
            flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return render


def generate_natural(source,destination,boxes=None,progress=lambda _:None,hint=None,quality='fast',section=None):
    first,last,fps,count,cycle,speed=build_cycle(source,boxes,lambda value:progress(value*.5),hint,quality,section=section)
    center=(first+last)//2
    _,_,_,background,original_points=reference_image(source,center,None if boxes is None else boxes[center],boxes)
    output_fps=30 if quality=='fast' else 60
    foot=max(original_points[j,1] for j in (27,28,29,30,31,32))
    tile=seamless_track(background,foot)
    size=output_size(quality)
    ratio=size[0]/SIZE[0]
    scroller=track_scroller(tile,size)
    n=round(count*output_fps/fps)
    shadow=np.zeros((size[1],size[0]),np.uint8)
    cv2.ellipse(shadow,(round(480*ratio),round(444*ratio)),(round(58*ratio),max(2,round(5*ratio))),0,0,360,48,-1,cv2.LINE_AA)
    shadow=cv2.GaussianBlur(shadow,(0,0),max(1,4*ratio))
    sx,sy,sw,sh=cv2.boundingRect(shadow)
    shadow_mask=cv2.cvtColor(255-shadow[sy:sy+sh,sx:sx+sw],cv2.COLOR_GRAY2BGR)
    cut_width=round(512*ratio);left=(size[0]-cut_width)//2
    # The gait repeats, so resize and crop each of its frames once. Work
    # directly on the runner's small rectangle rather than every pixel.
    layers=[]
    for sample in cycle:
        rgba=cv2.resize(sample,(cut_width,size[1]),interpolation=cv2.INTER_LINEAR)
        x,y,w,h=cv2.boundingRect(rgba[:,:,3])
        crop=rgba[y:y+h,x:x+w].copy()
        layers.append((left+x,y,crop))
    del cycle
    with video_encoder(destination,source,output_fps,quality) as write:
        for i in range(n):
            frame=scroller(speed*i/output_fps)
            if sw and sh:
                area=frame[sy:sy+sh,sx:sx+sw]
                area[:]=cv2.multiply(area,shadow_mask,scale=1/255)
            x,y,rgba=layers[i%len(layers)]
            if rgba.size:
                area=frame[y:y+rgba.shape[0],x:x+rgba.shape[1]]
                inverse=cv2.cvtColor(255-rgba[:,:,3],cv2.COLOR_GRAY2BGR)
                area[:]=cv2.add(cv2.multiply(area,inverse,scale=1/255),rgba[:,:,:3])
            if section is None:
                cv2.putText(frame,'AI SIDE VIEW / REPEATED GAIT',(round(22*ratio),round(32*ratio)),cv2.FONT_HERSHEY_SIMPLEX,.55*ratio,(245,245,245),1 if quality=='fast' else 2,cv2.LINE_AA)
            write(frame)
            if i%10==0:
                progress(55+43*(i+1)/n)
    progress(100)
    return first,last
