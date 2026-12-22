"""Experimental photo-textured side-view synthesis from the source video."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import mediapipe as mp
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from mediapipe.tasks.python import BaseOptions, vision
from side_view import MODEL, SIZE, estimate, prepare, region, pose_inside_region


def reference_image(source, index, box, boxes=None):
    cap = cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, original = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError('真横の参考フレームを読み込めませんでした。')
    photo = region(original, box) if box is not None else cv2.resize(original, (512, 512))
    options = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.IMAGE, output_segmentation_masks=True,
        min_pose_detection_confidence=.3, min_pose_presence_confidence=.3)
    with vision.PoseLandmarker.create_from_options(options) as detector:
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                         data=cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)))
    if not result.pose_landmarks or not pose_inside_region(result.pose_landmarks[0],box):
        raise RuntimeError('参考フレームの選手を検出できませんでした。')
    points = np.array([[p.x*512, p.y*512] for p in result.pose_landmarks[0]])
    alpha = np.clip(result.segmentation_masks[0].numpy_view().copy().squeeze(), 0, 1)
    if box is not None:
        x,y,w,h = box
        side=max(w,h)*1.65
        offset=np.array([x+w/2-side/2, y+h/2-side/2])
        original_points=points*side/512+offset
        matrix=np.array([[side/512,0,offset[0]],[0,side/512,offset[1]]])
        mask=cv2.warpAffine((alpha>.35).astype(np.uint8)*255,matrix,(original.shape[1],original.shape[0]))
    else:
        original_points=points*np.array([original.shape[1]/512, original.shape[0]/512])
        mask=cv2.resize((alpha>.35).astype(np.uint8)*255,(original.shape[1],original.shape[0]))
    mask=cv2.dilate(mask,np.ones((19,19),np.uint8))
    background=repair_background(source, index, original, mask, boxes)
    return photo, alpha, points, background, original_points


def repair_background(source,index,original,mask,boxes):
    """Fill masked runner pixels with aligned neighboring video frames."""
    height,width=original.shape[:2]
    mask=mask.copy()
    # Background must contain no runners, even when the user selected only
    # one of them. Detect the other people in the reference image once.
    try:
        from people import detect_people
        for person in detect_people(original,thorough=False):
            x,y,w,h=person['box'];margin=max(10,round(w*.12))
            cv2.rectangle(mask,(max(0,round(x-margin)),max(0,round(y-margin))),
                (min(width-1,round(x+w+margin)),min(height-1,round(y+h+margin))),255,-1)
    except Exception:
        pass
    # A dark pillar or a black camera margin can occupy an entire column.
    # Remove it rather than copying it into every repeated background tile.
    gray=cv2.cvtColor(original,cv2.COLOR_BGR2GRAY)
    threshold=max(38,min(75,float(np.median(gray))*.48))
    dark=(gray<threshold).mean(axis=0)>.55
    if dark.any():
        dark=cv2.dilate(dark.astype(np.uint8)[None,:],np.ones((1,max(5,width//80)),np.uint8))[0]>0
        mask[:,dark]=255
    obstructed=float(np.mean(dark))>.06

    # Lane markings often appear diagonal in a handheld recording. Apply a
    # vertical shear before joining strips, keeping the athlete's foot-level
    # reference fixed at the centre of the selected region.
    hsv=cv2.cvtColor(original,cv2.COLOR_BGR2HSV)
    white=((hsv[:,:,1]<95)&(hsv[:,:,2]>160)&(mask==0)).astype(np.uint8)*255
    # Prefer actual lane paint in the lower half, rather than the horizontal
    # horizon, fence, or grandstand edges in the upper half.
    white[:round(height*.43)]=0
    lines=cv2.HoughLinesP(cv2.Canny(white,50,150),1,np.pi/180,max(20,width//20),
        minLineLength=max(35,width//8),maxLineGap=max(8,width//35))
    slopes=[];weights=[]
    if lines is not None:
        for x1,y1,x2,y2 in np.asarray(lines).reshape(-1,4):
            dx=x2-x1;dy=y2-y1
            if abs(dx)<width*.12 or abs(dy)>abs(dx)*.65:continue
            slopes.append(dy/dx);weights.append(abs(dx))
    if slopes:
        order=np.argsort(slopes);values=np.asarray(slopes)[order];cumulative=np.cumsum(np.asarray(weights)[order])
        slope=float(values[np.searchsorted(cumulative,cumulative[-1]/2)])
        if .025<abs(slope)<.60:
            anchor=width/2 if boxes is None else boxes[index][0]+boxes[index][2]/2
            transform=np.float32([[1,0,0],[-slope,1,slope*anchor]])
            original=cv2.warpAffine(original,transform,(width,height),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            mask=cv2.warpAffine(mask,transform,(width,height),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_REPLICATE)
    # A track is predominantly horizontal. Joining the original, unobstructed
    # bands on either side preserves real track texture without a person-shaped
    # inpainting artifact, which becomes very conspicuous during camera motion.
    # A heavily obstructed source is not safe to stitch from isolated
    # patches: partially visible runners could remain. Use the original
    # colours and horizontal lane geometry instead of those fragments.
    if obstructed:
        return track_fallback(original,mask)
    occupied=np.any(mask>0,axis=0)
    columns=np.flatnonzero(occupied)
    if len(columns):
        width=original.shape[1]
        left=max(0,int(columns[0])-12)
        right=min(width,int(columns[-1])+13)
        a,b=original[:,:left],original[:,right:]
        if a.shape[1]+b.shape[1]>=width*.55:
            overlap=min(48,a.shape[1]//3,b.shape[1]//3)
            if overlap:
                weight=np.linspace(0,1,overlap)[None,:,None]
                blend=(a[:,-overlap:]*(1-weight)+b[:,:overlap]*weight).astype(np.uint8)
                joined=np.concatenate([a[:,:-overlap],blend,b[:,overlap:]],axis=1)
            else:
                joined=a if a.shape[1]>b.shape[1] else b
            if joined.shape[1]>0:
                return cv2.resize(joined,(width,original.shape[0]),interpolation=cv2.INTER_CUBIC)
        # In an eight-person race, the gaps between runners can supply more
        # usable background than the two outer edges alone.
        boundaries=np.flatnonzero(np.diff(np.r_[False,~occupied,False]))
        strips=[original[:,a+4:b-4] for a,b in zip(boundaries[::2],boundaries[1::2]) if b-a>=24]
        if strips and sum(strip.shape[1] for strip in strips)>=width*.10:
            joined=strips[0]
            for strip in strips[1:]:
                overlap=min(32,joined.shape[1]//4,strip.shape[1]//4)
                if overlap:
                    weight=np.linspace(0,1,overlap)[None,:,None]
                    blend=(joined[:,-overlap:]*(1-weight)+strip[:,:overlap]*weight).astype(np.uint8)
                    joined=np.concatenate([joined[:,:-overlap],blend,strip[:,overlap:]],axis=1)
                else:
                    joined=np.concatenate([joined,strip],axis=1)
            return cv2.resize(joined,(width,original.shape[0]),interpolation=cv2.INTER_CUBIC)
    # If every column contains an obstacle, use the clean track colour and
    # texture to reconstruct a simple horizontal backdrop. This avoids a
    # black pillar or another athlete repeatedly passing through the scene.
    if np.mean(occupied)>.82:
        return track_fallback(original,mask)
    remaining=mask.copy()
    background=original.copy()
    if boxes is not None:
        feature=cv2.SIFT_create(nfeatures=2500)
        keys,descriptors=feature.detectAndCompute(cv2.cvtColor(original,cv2.COLOR_BGR2GRAY),255-mask)
        cap=cv2.VideoCapture(str(source))
        try:
            for delta in (-18,18,-34,34,-50,50):
                i=index+delta
                if not 0<=i<len(boxes) or descriptors is None:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES,i)
                ok,donor=cap.read()
                if not ok:
                    continue
                donor_mask=np.full(mask.shape,255,np.uint8)
                x,y,w,h=boxes[i]
                cv2.rectangle(donor_mask,(round(x-12),round(y-12)),(round(x+w+12),round(y+h+12)),0,-1)
                other_keys,other_desc=feature.detectAndCompute(cv2.cvtColor(donor,cv2.COLOR_BGR2GRAY),donor_mask)
                if other_desc is None or len(other_desc)<8:
                    continue
                matches=cv2.BFMatcher().knnMatch(other_desc,descriptors,k=2)
                good=[pair[0] for pair in matches if len(pair)==2 and pair[0].distance<.72*pair[1].distance]
                if len(good)<12:
                    continue
                a=np.float32([other_keys[m.queryIdx].pt for m in good])
                b=np.float32([keys[m.trainIdx].pt for m in good])
                matrix,inliers=cv2.findHomography(a,b,cv2.RANSAC,3)
                if matrix is None or np.count_nonzero(inliers)<12:
                    continue
                size=(original.shape[1],original.shape[0])
                aligned=cv2.warpPerspective(donor,matrix,size)
                valid=cv2.warpPerspective(donor_mask,matrix,size,flags=cv2.INTER_NEAREST)>250
                replace=(remaining>0)&valid
                background[replace]=aligned[replace]
                remaining[replace]=0
                if not remaining.any():
                    break
        finally:
            cap.release()
    if remaining.any():
        background=cv2.inpaint(background,remaining,7,cv2.INPAINT_TELEA)
    return background


def track_fallback(frame,mask):
    """Build a modest, horizontal track from the source surface colours."""
    h,w=frame.shape[:2]
    source=frame[round(h*.43):]
    valid=(mask[round(h*.43):]==0)
    hsv=cv2.cvtColor(source,cv2.COLOR_BGR2HSV)
    valid&=(hsv[:,:,1]>40)&(hsv[:,:,2]>60)
    if valid.any():
        hues=hsv[:,:,0][valid];counts=np.bincount(hues,minlength=180)
        peak=int(np.argmax(counts));distance=np.minimum(abs(hsv[:,:,0].astype(int)-peak),180-abs(hsv[:,:,0].astype(int)-peak))
        surface=source[valid&(distance<12)]
        color=np.median(surface,axis=0) if len(surface) else np.array([90,115,170])
    else:color=np.array([90,115,170])
    rng=np.random.default_rng(17)
    # A robust row profile preserves the source's field, track and lighting
    # while discarding isolated people and objects. Add restrained texture so
    # the background can scroll like an actual tracking camera.
    profile=np.full((h,3),np.nan)
    for y in range(h):
        clean=frame[y][mask[y]==0]
        if len(clean)>=8:profile[y]=np.median(clean,axis=0)
    known=np.flatnonzero(np.isfinite(profile[:,0]))
    if len(known):
        for channel in range(3):profile[:,channel]=np.interp(np.arange(h),known,profile[known,channel])
    else:profile[:round(h*.27)]=[85,115,80];profile[round(h*.27):]=color
    image=np.broadcast_to(profile[:,None,:],(h,w,3)).copy()
    coarse=cv2.resize(rng.normal(0,3,(max(2,h//12),max(2,w//24))).astype(np.float32),(w,h),interpolation=cv2.INTER_LINEAR)
    texture=coarse[:,:,None]+rng.normal(0,1.4,(h,w,1))
    image=np.clip(image+texture,0,255).astype(np.uint8)
    # Suppress duplicate or slanted paint fragments, then draw clean lane
    # lines spanning the entire frame. Track colour remains from the source.
    start=round(h*.48)
    image[start:]=np.clip(color+texture[start:],0,255).astype(np.uint8)
    for y in np.linspace(h*.52,h*.96,5):cv2.line(image,(0,round(y)),(w-1,round(y)),(224,224,224),max(1,round(h/240)),cv2.LINE_AA)
    return image


def smooth_motion(view,available,fps,target_fps=60):
    """Filter pose jitter, interpolate continuously, and stabilize limb lengths."""
    if len(view)<2:
        return view,available,fps
    n=len(view)
    # Filter in the camera-independent side plane before interpolating frames.
    smooth=gaussian_filter1d(view.astype(float),sigma=max(.85,fps*.043),axis=0,mode='nearest')
    times=np.arange(n)/fps
    out_times=np.arange(round(n*target_fps/fps))/target_fps
    q=PchipInterpolator(times,smooth,axis=0)(np.minimum(out_times,times[-1]))
    valid=available[np.minimum(np.round(out_times*fps).astype(int),n-1)]
    # Body center remains consistent, and support height changes gradually.
    feet=np.max(q[:,[27,28,29,30,31,32],1],axis=1)
    support=maximum_filter1d(feet,size=max(3,round(target_fps*.13)))
    correction=440-gaussian_filter1d(support,sigma=target_fps*.055)
    correction=np.minimum(correction,440-feet)
    q[:,:,1]+=correction[:,None]
    return q,valid,target_fps


def warp_piece(frame, photo, opacity, source_a, source_b, dest_a, dest_b, radius,
               width_scale=None):
    src_vec=source_b-source_a
    dst_vec=dest_b-dest_a
    src_len=float(np.linalg.norm(src_vec))
    dst_len=float(np.linalg.norm(dst_vec))
    if src_len<4 or dst_len<2:
        return
    src_cross=np.array([-src_vec[1],src_vec[0]])/src_len
    dst_cross=np.array([-dst_vec[1],dst_vec[0]])/dst_len
    if width_scale is None:
        width_scale=np.clip(dst_len/src_len,.4,2.1)
    src=np.float32([source_a,source_b,source_a+src_cross*radius])
    dst=np.float32([dest_a,dest_b,dest_a+dst_cross*radius*width_scale])
    transform=cv2.getAffineTransform(src,dst)
    shape=np.zeros(opacity.shape,np.uint8)
    cv2.line(shape,tuple(source_a.astype(int)),tuple(source_b.astype(int)),255,max(2,round(2*radius)),cv2.LINE_AA)
    cv2.circle(shape,tuple(source_a.astype(int)),round(radius),255,-1,cv2.LINE_AA)
    cv2.circle(shape,tuple(source_b.astype(int)),round(radius),255,-1,cv2.LINE_AA)
    margin=radius*float(np.linalg.norm(transform[:,:2],ord=2))+3
    x0=max(0,int(min(dest_a[0],dest_b[0])-margin))
    y0=max(0,int(min(dest_a[1],dest_b[1])-margin))
    x1=min(SIZE[0],int(max(dest_a[0],dest_b[0])+margin)+1)
    y1=min(SIZE[1],int(max(dest_a[1],dest_b[1])+margin)+1)
    if x1-x0<2 or y1-y0<2:
        return
    transform[:,2]-=[x0,y0]
    crop_size=(x1-x0,y1-y0)
    soft=cv2.GaussianBlur(shape.astype(np.float32)/255,(0,0),1.6)
    try:
        a=cv2.warpAffine(opacity*soft,transform,crop_size)
        texture=cv2.warpAffine(photo,transform,crop_size)
    except cv2.error:
        # Nearly edge-on pieces can collapse to a subpixel-wide crop.
        return
    a=np.clip(a,0,1)
    weight=a[:,:,None]
    frame_crop=frame[y0:y1,x0:x1]
    frame_crop[:]=np.clip(frame_crop*(1-weight)+texture*weight,0,255).astype(np.uint8)


def synthesize(source, destination, boxes, progress=lambda _: None):
    poses,fps=estimate(source,boxes,lambda p:progress(p*.75))
    view,depth,quality,available=prepare(poses,fps)
    candidates=[]
    for i,pose in enumerate(poses):
        if pose is None:
            continue
        p,vis=pose
        lateral=(p[24]-p[23])+(p[12]-p[11])
        side=abs(lateral[2])/max(np.linalg.norm(lateral[[0,2]]),.001)
        score=side*float(np.mean(vis[[0,11,12,23,24,25,26,27,28]]))
        if boxes is not None:
            score*=min(1,boxes[i,3]/420)
        candidates.append((score,i))
    ref_index=max(candidates)[1]
    photo,alpha,p,background,original_points=reference_image(source,ref_index,None if boxes is None else boxes[ref_index],boxes)
    shoulder=(p[11]+p[12])/2
    hip=(p[23]+p[24])/2
    head=(p[0]+p[7]+p[8])/3
    torso=max(10,np.linalg.norm(shoulder-hip))
    # Use a scrolling crop of the unobstructed source track as the backdrop.
    bh,bw=background.shape[:2]
    zoom=max(SIZE[0]/bw,SIZE[1]/bh)*1.65
    enlarged=cv2.resize(background,(round(bw*zoom),round(bh*zoom)),interpolation=cv2.INTER_CUBIC)
    ref_foot=max(original_points[j,1] for j in (27,28,29,30,31,32))
    cy=float(np.clip(ref_foot*zoom-365,0,enlarged.shape[0]-540))
    # A single, continuously panned image avoids the old mirrored background seams.
    pan_limit=enlarged.shape[1]-960
    near_right=np.mean(depth[ref_index,[12,24]])<np.mean(depth[ref_index,[11,23]])
    view,available,fps=smooth_motion(view,available,fps)
    target_torso=np.linalg.norm((view[:,11]+view[:,12]-view[:,23]-view[:,24])/2,axis=1)
    width_scale=float(np.median(target_torso))/torso
    head_axis=(shoulder-head)/max(np.linalg.norm(shoulder-head),1)
    head_top=head-head_axis*torso*.13
    head_bottom=head+head_axis*torso*.13
    limbs=[(11,13,.13),(13,15,.10),(12,14,.13),(14,16,.10),(23,25,.18),(25,27,.13),(24,26,.18),(26,28,.13),(27,31,.10),(28,32,.10)]
    with tempfile.TemporaryDirectory() as folder:
        temporary=str(Path(folder)/'photo.mp4')
        writer=cv2.VideoWriter(temporary,cv2.VideoWriter_fourcc(*'mp4v'),fps,SIZE)
        if not writer.isOpened():
            raise RuntimeError('MP4を作成できませんでした。')
        try:
            for i in range(len(view)):
                offset=pan_limit*i/max(1,len(view)-1)
                frame=cv2.warpAffine(enlarged,np.float32([[1,0,-offset],[0,1,-cy]]),SIZE,
                                     flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                if available[i]:
                    q=view[i]
                    qs=(q[11]+q[12])/2
                    qh=(q[23]+q[24])/2
                    qhead=(q[0]+q[7]+q[8])/3
                    # Keep anatomical depth order consistent across the sequence.
                    # Per-frame ordering used to cause sudden changes at intersections.
                    shadow=np.zeros(frame.shape[:2],np.uint8)
                    cv2.ellipse(shadow,(round(qh[0]),446),(55,5),0,0,360,65,-1,cv2.LINE_AA)
                    shadow=cv2.GaussianBlur(shadow,(0,0),4)
                    frame[:]=(frame*(1-shadow[:,:,None]/255)).astype(np.uint8)
                    for layer in (0,1):
                        if layer==1:
                            cv2.line(frame,tuple(qs.astype(int)),tuple(qh.astype(int)),(21,23,25),round(torso*.45*width_scale),cv2.LINE_AA)
                            warp_piece(frame,photo,alpha,shoulder,hip,qs,qh,torso*.34,width_scale)
                            target_top=qhead-head_axis*torso*.13*width_scale
                            target_bottom=qhead+head_axis*torso*.13*width_scale
                            warp_piece(frame,photo,alpha,head_top,head_bottom,target_top,target_bottom,torso*.24,width_scale)
                        for a,b,r in limbs:
                            near=(a%2==0)==near_right
                            if near==bool(layer):
                                # The fixed-width matte keeps the limbs attached even
                                # when the original reference part is partly occluded.
                                color=(16,19,21) if a not in (27,28) else (34,165,159)
                                cv2.line(frame,tuple(q[a].astype(int)),tuple(q[b].astype(int)),color,
                                         max(3,round(torso*r*width_scale*1.2)),cv2.LINE_AA)
                                sa,sb=a,b
                                if np.linalg.norm(p[a]-p[b])<torso*.19:
                                    sa=a+1 if a%2 else a-1
                                    sb=b+1 if b%2 else b-1
                                    if a in (27,28) and b in (31,32):
                                        sb=b+1 if b%2 else b-1
                                warp_piece(frame,photo,alpha,p[sa],p[sb],q[a],q[b],torso*r,width_scale)
                cv2.putText(frame,'AI SYNTHESIZED SIDE VIEW', (22,32),cv2.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),2,cv2.LINE_AA)
                writer.write(frame)
                if i%5==0:
                    progress(55+43*(i+1)/len(view))
        finally:
            writer.release()
        if shutil.which('ffmpeg'):
            result=subprocess.run(['ffmpeg','-y','-loglevel','error','-i',temporary,'-i',str(source),'-map','0:v:0','-map','1:a:0?','-c:v','libx264','-pix_fmt','yuv420p','-crf','19','-c:a','aac','-movflags','+faststart',str(destination)],capture_output=True)
            if result.returncode:
                raise RuntimeError(result.stderr.decode(errors='replace'))
        else:
            shutil.copyfile(temporary,destination)
    progress(100)
    return ref_index
