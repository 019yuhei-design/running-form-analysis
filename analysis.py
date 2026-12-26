#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math
from types import SimpleNamespace

import cv2
import numpy as np
import mediapipe as mp

# The hosted free instance has a small CPU allocation. Avoid OpenCV creating
# competing worker threads for each optical-flow and resize operation.
if os.getenv("RENDER"):
    cv2.setNumThreads(1)

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# MediaPipeの骨格モデルの場所
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "pose_landmarker_lite.task"
)

# Conservative upper bound for rejecting incompatible distance/time estimates.
MAX_STEP_SPEED = 13.0

class NoRunnerDetected(ValueError):
    pass


# ==========================================
# MediaPipe PoseLandmarker の番号
# ==========================================

# 骨格をつなぐ線
POSE_CONNECTIONS = [

    # 顔
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 7),

    (0, 4),
    (4, 5),
    (5, 6),
    (6, 8),

    # 肩
    (11, 12),

    # 左腕
    (11, 13),
    (13, 15),

    # 右腕
    (12, 14),
    (14, 16),

    # 左手
    (15, 17),
    (15, 19),
    (15, 21),
    (17, 19),

    # 右手
    (16, 18),
    (16, 20),
    (16, 22),
    (18, 20),

    # 胴体
    (11, 23),
    (12, 24),
    (23, 24),

    # 左脚
    (23, 25),
    (25, 27),

    # 右脚
    (24, 26),
    (26, 28),

    # 左足
    (27, 29),
    (29, 31),
    (27, 31),

    # 右足
    (28, 30),
    (30, 32),
    (28, 32),
]


# ==========================================
# 骨格を動画に描画する
# ==========================================

import time


def coaching(samples, condition, total, hz):
    if condition not in ("side","accel"):
        return dict(note="脚の動きを見るには、真横から撮影して走行区間を指定してください。")
    if len(samples)<max(12,hz,0.6*total):
        return dict(note="両脚を確認できるコマが不足しています。全身が1秒以上見える場面を選んでください。")
    low,high = np.percentile(samples,[10,90],axis=0)
    span = high-low
    if min(span)<20:
        return dict(note="膝の曲げ伸ばしを十分に確認できません。走っている区間を選び直してください。")
    stats = f"膝の角度の変化幅は左 {span[0]:.0f}°、右 {span[1]:.0f}°。両脚が見えた{len(samples)}コマの中央80%で計算しました。"
    if abs(span[0]-span[1])>=15:
        side = "左" if span[0]<span[1] else "右"
        focus = f"{side}脚の変化幅が小さく映っています。撮影角度や脚の重なりでも差が出ます。"
        demo = "march"
        drill = "ゆっくり足踏みして左右のリズムを確認。続けて軽く走り、反対側から撮っても同じ脚に差が出るか見てみましょう。"
    elif condition=="accel":
        focus = "加速中の脚の切り替えに注目しましょう。"
        demo = "accel"
        drill = "歩きから軽いランに移り、少しずつテンポを上げます。最初の数歩で左右のリズムが乱れないか動画で確認しましょう。"
    else:
        focus = "一定の速さで脚を切り替えるリズムに注目しましょう。"
        demo = "skip"
        drill = "軽いスキップからゆったりしたランにつなげます。切り替えた後も左右の足音が一定か聞いてみましょう。"
    return dict(stats=stats,focus=focus,drill=drill,demo=demo)


def form_issue(plant,training,tips):
    landings=[s["landing"] for s in plant if s.get("landing")]
    ahead=[s for s in landings if s["ahead"]]
    if len(ahead)>=2 and len(ahead)/len(landings)>=.6:
        return dict(text=f"着地したとき、足首が腰より大きく前に出ています。確認できた{len(landings)}歩のうち{len(ahead)}歩で見られました。",
                    at=max(ahead,key=lambda s:s["offset"])["time"])
    for item in training:
        if item.get("evidence"):
            return item["evidence"]
    if ahead:
        return dict(text=f"足首が腰より大きく前に出て見えたのは、確認できた{len(landings)}歩のうち{len(ahead)}歩です。毎回の癖かは判断できません。",
                    at=ahead[0]["time"])
    if tips:
        return dict(text=tips["goal"],at=tips["check"])
    return dict(text="連続して追えた区間が短く、課題を特定できませんでした。",at=None)


def feedback(angles, times, hz, condition, coach):
    """Compare non-overlapping one-second windows, excluding gaps in tracking."""
    width = max(8, round(hz))
    windows = []
    for i in range(0, len(angles)-width+1, width):
        if times[i+width-1]-times[i] > 1.2:
            continue
        low,mid,high = np.percentile(angles[i:i+width],[10,50,90])
        windows.append((round(float(high-low),1),round(times[i],2),round(float(mid),1)))
    if not windows:
        return None
    best = min(windows)
    spread,at,mid = best
    worst = max(windows)
    if spread<10:
        good = f"上体の前傾が安定。約1秒間の傾きの差は{spread:.1f}°。"
    elif len(windows)>1 and worst[0]-spread>=3:
        good = f"この区間は今回の中で上体が比較的安定（傾きの差{spread:.1f}°）。"
    else:
        good = "上体が安定した区間は確認できませんでした。"
        at = None
    check = None
    goal = "今回の映像では、はっきりした課題を特定できませんでした。"
    if coach.get("demo")=="march":
        goal=coach.get("focus") or "左右の膝の曲げ伸ばしの幅に差があります。"
    elif condition!="accel" and len(windows)>1 and worst[0]>=10 and worst[0]-spread>=3:
        check=worst[1]
        goal=f"{check}秒付近では上体の傾きが約1秒間で{worst[0]:.1f}°変化し、安定した区間（{spread:.1f}°）より大きく揺れています。"
    return dict(good=good,goal=goal,at=at,check=check)


class Tracker:
    def __init__(self, point):
        self.point = point
        self.last = None
        self.lost = False

    def select(self, poses, frame):
        if self.lost:
            return
        h,w = frame.shape[:2]
        candidates = []
        for pose in poses:
            if min(p.visibility for p in [pose[i] for i in (11,12,23,24)])<.45:
                continue
            xy = np.array([(p.x*w,p.y*h) for p in pose])
            shoulder, hip = xy[11:13].mean(0), xy[23:25].mean(0)
            center = (shoulder+hip)/2
            scale = np.linalg.norm(shoulder-hip)
            if scale < 10 or not (0<=center[0]<w and 0<=center[1]<h):
                continue
            x,y = center.astype(int)
            d = max(2,int(scale*.13))
            color = frame[max(0,y-d):y+d,max(0,x-d):x+d].mean((0,1))
            if self.last is None:
                score = np.linalg.norm(center-self.point*[w,h])/scale
                if score>.75:
                    continue
            else:
                prev,size,vel = self.last
                delta = np.linalg.norm(color-self.color)
                dist = np.linalg.norm(center-prev-vel)/size
                if delta>85 or dist>.8 or not .65<scale/size<1.5:
                    continue
                score = dist + delta/150
            candidates.append((score,center,scale,color,pose,xy))
        candidates.sort(key=lambda c:c[0])
        if not candidates or (len(candidates)>1 and candidates[1][0]-candidates[0][0]<.25):
            self.lost = True
            return
        _,center,size,color,pose,xy = candidates[0]
        if self.last is None:
            self.color = color
        velocity = center-self.last[0] if self.last else np.zeros(2)
        self.last = center,size,velocity
        return pose,xy


class Run:
    def __init__(self, number, point, start):
        self.number = number
        self.start = start
        self.tracker = Tracker(np.asarray(point))
        self.start_samples = []
        self.angles = []
        self.samples = []
        self.positions = []
        self.joints = []
        self.times = []
        self.ankle_separation = []
        self.metric_positions = []
        self.foot_samples = []
        self.ground_samples = []
        self.world_foot_samples = []
        self.instant_gaps = []
        self.forward_samples = []
        self.height_samples = []
        self.height_times = []
        self.view_projections = []
        self.arm_samples = []
        self.arm_times = []
        self.knee_times = []
        self.elbow_samples = []

    def record(self, frame, match):
        pose,xy = match
        heel = xy[29:31].mean(0)
        toe = xy[31:33].mean(0)
        scale = self.tracker.last[1]
        foot = max(xy[27,1],xy[28,1])
        self.positions.append((self.tracker.last[0][0],foot,scale,(toe[0]-heel[0])/scale,
                               np.linalg.norm(xy[11]-xy[12])/scale))
        self.joints.append(xy.astype(np.int16))
        self.ankle_separation.append(
            float((xy[27,0]-xy[28,0])/scale)
            if min(pose[k].visibility for k in (23,24,27,28))>=.6 else None)

        dx,dy = xy[11:13].mean(0)-xy[23:25].mean(0)
        self.angles.append(math.degrees(math.atan2(abs(dx),-dy)))
        if (self.times and self.times[-1]<1.5 and self.positions[-1][4]<.68
                and dy<0 and min(pose[k].visibility for k in (11,12,23,24))>=.6):
            self.start_samples.append((self.times[-1],self.angles[-1]))
        if self.positions[-1][4]<.68 and min(pose[k].visibility for k in (11,12,13,14,15,16))>=.6:
            self.arm_samples.append(((xy[15,0]-xy[11,0])/scale,(xy[16,0]-xy[12,0])/scale))
            self.arm_times.append(self.times[-1])
            elbows=[]
            for j in (11,12):
                a,b=xy[[j,j+4]]-xy[j+2]
                norm=np.linalg.norm(a)*np.linalg.norm(b)
                if norm>1:
                    elbows.append(math.degrees(math.acos(np.clip(a@b/norm,-1,1))))
            if len(elbows)==2:
                self.elbow_samples.append((self.times[-1],*elbows))
        toe_vectors = [xy[j+2,0]-xy[j,0] for j in (29,30)
                       if min(pose[k].visibility for k in (j,j+2))>=.5]
        forward = float(np.median(toe_vectors)/scale) if toe_vectors else None
        self.forward_samples.append((math.degrees(math.atan2(dx,-dy)),forward))
        knees = []
        for j in (23,24):
            if min(pose[k].visibility for k in (j,j+2,j+4))<.5:
                continue
            a,b = xy[[j,j+4]]-xy[j+2]
            norm = np.linalg.norm(a)*np.linalg.norm(b)
            if norm>1:
                knees.append(math.degrees(math.acos(np.clip(a@b/norm,-1,1))))
        if len(knees)==2:
            self.samples.append(knees)
            self.knee_times.append(self.times[-1])

    def summary(self,condition,hz):
        launch = None
        if condition=="start":
            launch = start_analysis(self.start_samples)
            condition = "accel"
        n = len(self.angles)
        ready = n>=max(8,hz)
        lo,mid,hi = np.percentile(self.angles,[10,50,90])
        coach = coaching(self.samples,condition,n,hz)
        side_view = condition in ("side","accel") or (
            not condition and np.median([p[4] for p in self.positions])<.68)
        steps = estimate_steps(self.times,self.ankle_separation,hz) if side_view else None
        stride = automatic_stride(self.metric_positions,hz) if side_view else None
        method = "映像の移動距離"
        if stride is None and side_view:
            stride = stance_stride(self.foot_samples,hz)
            method = "接地中の脚の動き"
        # Prefer sufficiently clear side-on frames; do not pick values merely for being larger.
        projections=self.view_projections
        clear=[p[4]<(.68 if projections else .48) and p[2]>=18 and (
            not projections or (projections[i] is not None and projections[i]>=.87))
            for i,p in enumerate(self.positions)]
        clear_feet=[f if ok else None for f,ok in zip(self.foot_samples,clear)]
        clear_metric=[p if ok else None for p,ok in zip(self.metric_positions,clear)]
        # A useful side-on section can exist even when the rest of the clip is oblique.
        side_reference=integrated_contact_distances(clear_feet,clear_metric,hz,
                                                    min_intervals=1 if projections else 2) if condition!="other" else {}
        overall=integrated_contact_distances(self.foot_samples,self.metric_positions,hz) if side_view else {}
        if len(side_reference)==2:
            directional=dict(side_reference)
            direction_method={key:"真横に近い区間の着地移動" for key in directional}
        else:
            directional=dict(overall)
            direction_method={key:"解析区間の着地間移動" for key in directional}
            for key,value in side_reference.items():
                if key not in directional:
                    directional[key]=value
                    direction_method[key]="真横に近い区間の着地移動"
        if side_view:
            for key,value in directional_steps(self.foot_samples,self.metric_positions,hz).items():
                if key not in directional:
                    directional[key]=value
                    direction_method[key]="着地位置の移動"
        if side_view and len(directional)<2:
            for key,value in approximate_directional_steps(self.foot_samples,hz).items():
                if key not in directional:
                    directional[key]=value
                    direction_method[key]="接地間隔と速度の概算"
        if len(directional)<2:
            for key,value in approximate_directional_steps(self.world_foot_samples,hz,min_intervals=2).items():
                if key not in directional:
                    directional[key]=value
                    direction_method[key]="3D骨格の参考推定"
        # ground_samples already exclude frames where the runner is not side-on.
        ground_events=ground_contact_events(self.ground_samples,self.metric_positions,hz) if condition!="other" else []
        contacts=confirmed_contact_distances(self.ground_samples,self.metric_positions,hz,ground_events,
                                             projections if projections else None)
        # A short observed interval fills a missing direction; it cannot replace
        # an existing estimate based on several intervals in a longer run.
        if projections:
            # A genuinely side-on landing interval takes precedence over estimates
            # built from oblique views or approximate ankle transitions.
            directional={} if contacts else dict(side_reference)
            # A short side-view estimate can be distorted by one imperfect
            # landing transition. Suppress it when the larger set of observed
            # transitions strongly disagrees about the same direction.
            if directional:
                observed=integrated_contact_distances(self.foot_samples,self.metric_positions,hz,min_intervals=1)
                directional={key:value for key,value in directional.items()
                             if key not in observed or abs(value-observed[key])<=.20*max(value,observed[key])}
                side_reference=dict(directional)
            direction_method={key:"真横に近い区間の着地候補の概算" for key in directional}
            if not directional and not contacts and condition!="other":
                world_reference=approximate_directional_steps(self.world_foot_samples,hz,min_intervals=3)
                if len(world_reference)==2 and not directional_disagreement(world_reference):
                    directional=world_reference
                    direction_method={key:"3D骨格の接地間隔・速度からの参考推定" for key in directional}
            if not directional and not contacts and condition!="other":
                # Missing 3D yaw data can hide a usable side-on landing pair.
                # Accept a projected ground distance only when the image itself
                # is sufficiently side-on; never invent the missing angle.
                visible=[p[4]<.42 and p[2]>=18 and (projections[i] is None or projections[i]>=.82)
                         for i,p in enumerate(self.positions)]
                visible_ground=[f if ok else None for f,ok in zip(self.ground_samples,visible)]
                visible_metric=[p if ok else None for p,ok in zip(self.metric_positions,visible)]
                projected=confirmed_contact_distances(visible_ground,visible_metric,hz)
                if directional_disagreement({key:value["value"] for key,value in projected.items()}):
                    projected={}
                for key,value in projected.items():
                    value["unadjusted"]=True
                contacts.update(projected)
                # Also allow a single direction when two different ways of
                # measuring the same alternating step agree.
                if not contacts:
                    observed=integrated_contact_distances(self.foot_samples,self.metric_positions,hz,min_intervals=1)
                    world_reference=approximate_directional_steps(self.world_foot_samples,hz,min_intervals=1)
                    directional=agreeing_step_estimates(observed,world_reference)
                    direction_method={key:"映像の移動と3D骨格が一致した参考値" for key in directional}
            stride=None
        else:
            contacts={key:measurement for key,measurement in contacts.items()
                      if measurement["count"]>=2 or key not in directional}
        for key,measurement in contacts.items():
            directional[key]=measurement["value"]
            direction_method[key]="画面上の接地距離（角度補正なし）" if measurement.get("unadjusted") else "真横に近い区間の接地距離" if projections else "接地した足先の移動距離"
        stride_disagreement = directional_disagreement(directional)
        if stride_disagreement and len(contacts)<2:
            # Incompatible estimates from different methods cannot establish a
            # reliable average. Keep only a direction with direct contact evidence.
            directional={key:value for key,value in directional.items() if key in contacts}
            direction_method={key:value for key,value in direction_method.items() if key in directional}
            side_reference={key:value for key,value in side_reference.items() if key in directional}
            stride=None
        if len(directional)==2:
            stride=round(float(np.mean(list(directional.values()))),2)
            method="左右の着地間隔の平均"
        instant = instant_foot_width(self.world_foot_samples if any(self.world_foot_samples) else self.foot_samples)
        if self.instant_gaps:
            target=np.percentile([v for v,t in self.instant_gaps],85)
            gap,t=min(self.instant_gaps,key=lambda item:abs(item[0]-target))
            instant["either"]=dict(value=round(float(gap),1),time=round(float(t),2))
        reason = stride_reason(self.foot_samples,self.world_foot_samples,hz,side_view,directional)
        if projections and not directional and hz>=12:
            reason="真横に近い場面で左右の着地を連続して確認できませんでした。"
        stride_uncertain = stride_disagreement or bool(directional and (
            len(contacts)<2 or any(value["count"]<2 or value.get("unadjusted") for value in contacts.values())))
        posture = posture_feedback(self.forward_samples, side_view, condition)
        side_times={t for t,p in zip(self.times,self.positions) if p[4]<.68} if condition!="other" else set()
        knees=[(value,t) for value,t in zip(self.samples,self.knee_times) if t in side_times]
        training = technique_advice(self.foot_samples if side_view else [],self.world_foot_samples,hz,condition,posture,
                                    [value for value,t in knees],self.arm_samples if condition!="other" else (),
                                    ground_events=ground_events,ground_feet=self.foot_samples,knee_times=[t for value,t in knees],
                                    arm_times=self.arm_times,elbow_samples=self.elbow_samples if condition!="other" else ())
        model_height = estimate_model_height(self.height_samples)
        cycle = None
        support=support_review(self,ground_events,hz)
        if condition!="other":
            rhythm=rhythm_step(self,hz)
            if rhythm and (not directional or (rhythm["count"]>=3 and len(directional)==1
                                               and sum(c["count"] for c in contacts.values())<=1)):
                cycle=rhythm
                local=[h for t,h in zip(self.height_times,self.height_samples)
                       if cycle["start"]-.005<=t<=cycle["end"]+.005]
                model_height=estimate_model_height(local) or model_height
                stride=cycle["value"]
                method="脚の開閉と腰の移動から推定"
            elif not directional or (len(directional)==1 and not contacts and not side_reference):
                cycle=cycle_step(self.metric_positions,self.positions,projections,hz)
                if cycle and directional:
                    other=next(iter(directional.values()))
                    cycle["conflict"]=abs(other-cycle["value"])>.2*max(other,cycle["value"])
                    directional={}
                    direction_method={}
                    stride=None
                    stride_uncertain=False
        plant=planted_leg(self,ground_events,hz)
        tips=feedback(self.angles,self.times,hz,condition,coach)
        return dict(issue=form_issue(plant,training,tips),plant=plant,support=support,cycle=cycle,launch=launch,auto_stride=stride,directional=directional,side_reference=side_reference,instant=instant,direction_method=direction_method,contacts=contacts,stride_reason=reason,stride_uncertain=stride_uncertain,stride_disagreement=stride_disagreement,stride_method=method,posture=posture,training=training,steps=steps,model_height=model_height,tips=tips,
                    number=self.number,start=round(self.start,2),duration=round(self.times[-1]-self.start+1/hz,2),
                    lost=self.tracker.lost,detected=n,ready=ready,
                    lean=round(float(mid),1),spread=round(float(hi-lo),1),
                    coach=coach)


def start_analysis(samples):
    windows = []
    for i in range(3):
        start = i / 2
        points = [(t,a) for t,a in samples if start<=t<start+.5 and 0<=a<90]
        if len(points)>=3 and points[-1][0]-points[0][0]>=.2:
            windows.append(dict(time=start, angle=round(float(np.median([a for _,a in points])))))
    message = "動き出しから肩と腰が真横に映る動画で試してください。"
    if len(windows)>=2 and windows[0]["time"]==0:
        change = windows[0]["angle"]-windows[-1]["angle"]
        if abs(change)<5:
            message = "最初と最後の区間で上体の傾きはほぼ同じです。"
        elif change>0:
            message = f"最初の区間より最後の区間で上体が約{change}°起きています。"
        else:
            message = f"最初の区間より最後の区間で上体の傾きが約{-change}°大きくなっています。"
    return dict(windows=windows, message=message)


def model_height_sample(world, pose):
    """Estimate the AI skeleton's standing scale from bone lengths, in metres."""
    if world is None or len(world)<33:
        return None
    if min(pose[i].visibility for i in (11,12,23,24))<.5:
        return None
    if max(pose[7].visibility,pose[8].visibility)<.5:
        return None
    xyz=np.asarray([(p.x,p.y,p.z) for p in world],float)
    if not np.isfinite(xyz).all():
        return None
    lengths=[]
    for hip,knee,ankle,heel in ((23,25,27,29),(24,26,28,30)):
        if min(pose[i].visibility for i in (hip,knee,ankle,heel))<.5:
            continue
        thigh=np.linalg.norm(xyz[hip]-xyz[knee])
        shin=np.linalg.norm(xyz[knee]-xyz[ankle])
        foot=np.linalg.norm(xyz[ankle]-xyz[heel])
        if .15<thigh<.65 and .15<shin<.65 and .015<foot<.18:
            lengths.append(thigh+shin+foot)
    if not lengths:
        return None
    shoulders=xyz[11:13].mean(axis=0)
    hips=xyz[23:25].mean(axis=0)
    ears=xyz[7:9].mean(axis=0)
    torso=np.linalg.norm(shoulders-hips)
    neck_head=np.linalg.norm(ears-shoulders)
    head_top=.65*np.linalg.norm(xyz[7]-xyz[8])
    height=float(np.mean(lengths)+torso+neck_head+head_top)
    if .25<torso<.75 and .08<neck_head<.45 and .04<head_top<.18 and .8<height<2.3:
        return height
    return None


def estimate_model_height(samples):
    values=[v for v in samples if v is not None]
    if len(values)<5:
        return None
    median=float(np.median(values))
    if np.ptp(np.percentile(values,[20,80]))>.20*median:
        return None
    return round(median,3)


def technique_advice(feet,world_feet,hz,condition,posture,knee_samples=(),arm_samples=(),
                     ground_events=(),ground_feet=(),knee_times=(),arm_times=(),elbow_samples=()):
    """Use visible motion for cues; provide a general drill when observations are insufficient."""
    samples=[f for f in feet if f is not None]
    if len(samples)<hz*1.3:
        samples=[f for f in world_feet if f is not None]
    events=[]
    if len(samples)>=max(15,hz*1.3):
        arr=np.asarray(samples,float)
        facing=arr[:,7]
        reliable=abs(facing)>.075
        sign=np.sign(np.median(facing[reliable])) if reliable.any() else 0
        if reliable.sum()>=.4*len(arr) and np.mean(facing[reliable]*sign>0)>=.75:
            previous=None
            for a,b,c in zip(arr,arr[1:],arr[2:]):
                if c[0]-a[0]>3.2/hz:
                    previous=None
                    continue
                h=(b[2]-b[4])/b[6]
                next_h=(c[2]-c[4])/c[6]
                if min(abs(h),abs(next_h))<.04 or h*next_h<=0:
                    continue
                side=0 if h>0 else 1
                col=1+2*side
                if -sign*(c[col]*c[5]-b[col]*b[5])<=0:
                    continue
                if previous is not None and previous!=side:
                    events.append((b[0],side,b[col]*sign/b[6]))
                previous=side
    ground_observations=[]
    for t,side,i,segment,direction in ground_events:
        if i<len(ground_feet) and ground_feet[i] is not None:
            sample=ground_feet[i]
            ground_observations.append((t,side,sample[1+2*side]*direction/sample[6]))
    if len(ground_observations)>=4 and len({item[1] for item in ground_observations})==2:
        events=ground_observations
    contacts=[v for t,side,v in events]
    interval_samples=[(b[0]-a[0],a[0]) for a,b in zip(events,events[1:])
                      if a[1]!=b[1] and .13<=b[0]-a[0]<=.55]
    intervals=[value for value,t in interval_samples]
    reach = float(np.mean(np.asarray(contacts)>.35)) if len(contacts)>=4 else None
    variation = float(np.std(intervals)/np.mean(intervals)) if len(intervals)>=4 else None
    evidence={}
    if reach is not None and reach>=.6:
        count=sum(v>.35 for v in contacts)
        t,_,_=max(events,key=lambda event:event[2])
        evidence["接地・足を戻す"]=dict(text=f"接地候補{len(contacts)}回のうち{count}回で、足首が腰より前に大きく離れています。",at=round(t,2))
    if variation is not None and variation>.25 and condition!="accel":
        low,high=np.percentile(intervals,[10,90])
        _,t=max(interval_samples)
        evidence["脚の切り替え・リズム"]=dict(text=f"着地候補間の間隔はおよそ{low:.2f}〜{high:.2f}秒でした。",at=round(t,2))
    knee_gap = None
    if len(knee_samples)>=max(12,hz):
        low,high=np.percentile(knee_samples,[10,90],axis=0)
        spans=high-low
        if min(spans)>=20:
            knee_gap=float(spans[0]-spans[1])
            if abs(knee_gap)>=15:
                side=int(knee_gap>0)
                at=round(knee_times[int(np.argmin(np.asarray(knee_samples)[:,side]))],2) if len(knee_times)==len(knee_samples) else None
                evidence["左右の脚の動き"]=dict(text=f"膝の曲げ伸ばしの幅は左約{spans[0]:.0f}°、右約{spans[1]:.0f}°。映像上で約{abs(knee_gap):.0f}°の差が見えます。",at=at)
    arm_gap=None
    if len(arm_samples)>=max(12,hz):
        low,high=np.percentile(arm_samples,[10,90],axis=0)
        spans=high-low
        if min(spans)>.25 and abs(spans[0]-spans[1])>.25:
            arm_gap=float(spans[0]-spans[1])
            side=int(arm_gap>0)
            at=round(arm_times[int(np.argmax(np.asarray(arm_samples)[:,side]))],2) if len(arm_times)==len(arm_samples) else None
            difference=100*(1-min(spans)/max(spans))
            evidence["腕と脚の連動"]=dict(text=f"映像上で片方の腕の前後の振り幅が、もう片方より約{difference:.0f}%小さく見えます。",at=at)
    elbow_extension=None
    if len(elbow_samples)>=max(12,hz):
        angles=np.asarray(elbow_samples,float)
        extended=angles[:,1:]>150
        ratios=extended.mean(axis=0)
        side=int(np.argmax(ratios))
        if ratios[side]>=.55:
            elbow_extension="左" if side==0 else "右"
            at=round(float(angles[np.argmax(angles[:,side+1]),0]),2)
            evidence["腕振り・肘の動き"]=dict(text=f"{elbow_extension}肘が大きく伸びた姿勢が、読み取れたコマの約{ratios[side]*100:.0f}%に見られました。",at=at)
    result=choose_training(reach,variation,knee_gap,condition,posture,len(contacts)>=4,arm_gap,elbow_extension)
    for plan in result:
        if plan["title"] in evidence:
            plan["evidence"]=evidence[plan["title"]]
    return result


def choose_training(reach,variation,knee_gap,condition,posture,has_contacts,arm_gap=None,elbow_extension=None):
    """Choose only the drills related to the user's observed features."""
    candidates=[]
    def add(priority,**drill):
        candidates.append((priority,drill))
    if reach is not None and reach>=.6:
        add(100,title="接地・足を戻す",observation="接地候補の多くで足が腰より前に見えます。",
            cue="足を前へ伸ばしすぎず、自然に腰の近くへ戻そう。",
            muscles="お尻・もも裏・ふくらはぎ",
            drill="Aマーチ → 小さな足踏みラン",
            how="膝を軽く上げ、反対の腕を前へ。上げた足を地面にゆっくり戻し、軽いランへつなげます。",
            amount="10mのAマーチを2本、10mの軽いランを2本。間は歩いて休憩。",
            strength="仰向けのヒップリフトを8回程度。",
            check="横から撮り、着地候補で足首と腰の位置を見比べる。")
    if knee_gap is not None and abs(knee_gap)>=15:
        side="右" if knee_gap>0 else "左"
        add(90,title="左右の脚の動き",observation=f"{side}膝の曲げ伸ばしの幅が反対側より小さく映っています。",
            cue="左右同じリズムで、力まず脚を運ぼう。",
            muscles="股関節周り・もも裏・もも前",
            drill="その場の左右交互マーチ",
            how="右膝と左腕、左膝と右腕をゆっくり交互に前へ。動きは無理に大きくしません。",
            amount="左右10回ずつを1〜2セット。休憩してから軽いラン10m。",
            strength="壁に手を添えて片脚で立ち、左右10秒ずつ。",
            check="反対側から撮影しても、同じ脚に差が映るか確認。")
    if variation is not None and variation>.25 and condition!="accel":
        add(80,title="脚の切り替え・リズム",observation="接地候補の間隔にばらつきが見られます。",
            cue="急いで脚を回すより、足音と腕振りをそろえよう。",
            muscles="股関節を曲げる筋肉・もも裏・ふくらはぎ",
            drill="Aスキップ → リズムラン",
            how="小さく弾みながら膝と反対の腕を動かし、一定のリズムで軽く走り出します。",
            amount="10mの軽いスキップを2本、10mのリズムランを2本。",
            strength="その場の軽いマーチを左右10回ずつ。",
            check="同じ速度で撮影し、左右の足音の間隔を聞き比べる。")
    if arm_gap is not None:
        side="右" if arm_gap>0 else "左"
        add(78,title="腕と脚の連動",observation=f"{side}腕の前後の振り幅が反対側より小さく映っています。撮影角度の影響もあります。",
            cue="肩の力を抜き、反対の脚と腕を同じタイミングで動かそう。",
            muscles="肩周り・背中・体幹",
            drill="立位の腕振り → 交互マーチ",
            how="肘を軽く曲げ、肩をリラックスして前後に振ります。右腕と左膝、左腕と右膝をそろえます。",
            amount="腕振り10秒を2回。交互マーチ10mを1〜2本。",
            strength="四つんばいで反対の腕と脚を伸ばし戻す（左右5回程度）。",
            check="横から撮り、左右で腕が止まっていないか、肩がすくまないか確認。")
    elif elbow_extension is not None:
        add(77,title="腕振り・肘の動き",observation=f"{elbow_extension}肘が伸びたままに見える場面が多くあります。",
            cue="肩をリラックスし、肘が自然に曲がった状態で腕を前後に運ぼう。",
            muscles="肩周り・背中・体幹",
            drill="その場のゆっくり腕振り → 軽いラン",
            how="肩の力を抜き、肘を楽に曲げて前後に振ります。",
            amount="腕振り10秒を2回。軽いラン10mを1〜2本。",
            strength="四つんばいで反対の腕と脚を伸ばす（左右5回程度）。",
            check="次の動画で、腕が力まず前後に動いているか確認。")
    if posture.get("label")=="上体が後ろに傾き気味":
        add(75,title="上体・姿勢",observation=posture["message"],
            cue="胸を反らせすぎず、頭から腰を自然に伸ばそう。",
            muscles="体幹・お尻・肩周り",
            drill="壁マーチ → 歩きからラン",
            how="壁に両手を軽く置き、足を交互に小さく持ち上げる。壁から離れて自然に歩き、軽く走ります。",
            amount="壁マーチ左右5回、歩きからラン10mを2本。",
            strength="四つんばいで反対の腕と脚をゆっくり伸ばす（左右5回）。",
            check="前へ倒しすぎず、肩が腰より後ろへ反らないか確認。")
    if condition=="accel" and not candidates:
        add(65,title="加速のつなぎ",observation="加速区間として撮影されています。",
            cue="出だしから一歩ずつテンポを上げる意識。",
            muscles="お尻・もも前・ふくらはぎ",
            drill="歩き → 軽い加速",
            how="歩いて腕を前後に振り、自然に速歩からランへ移ります。腰だけを折らないようにします。",
            amount="15mを2本。歩いて戻り、十分休憩。",
            strength="椅子からゆっくり立ち座りを8回程度。",
            check="急に体を起こさず、腕と脚のテンポを自然に上げられるか。")
    if not candidates and has_contacts:
        add(50,title="接地リズムの維持",observation="今回の映像から優先する大きな動きの差は特定できませんでした。",
            cue="今のリズムを保ち、肩に力を入れずに走ろう。",
            muscles="ふくらはぎ・お尻・体幹",
            drill="アンクリング → 軽いラン",
            how="小さな足踏みで足首を自然に使い、軽い短距離走につなげます。",
            amount="10mを2本。間は歩いて戻ります。",
            strength="壁に手を添え、両足でかかとをゆっくり上げ下げ（8回程度）。",
            check="足音と腕振りが安定するか、同じ角度から撮影して確認。")
    if not candidates:
        add(10,title="まずは走りの基本を確認",observation="映像から特定の改善点を判断する情報が不足しています。一般的な練習を提案します。",
            cue="無理に速く脚を回さず、左右をそろえよう。",
            muscles="股関節周り・もも裏・お尻",
            drill="ゆっくりAマーチ",
            how="膝と反対側の腕を動かし、ゆっくり足を交互に戻します。",
            amount="左右10回、10mの軽いランを1〜2本。",
            strength="無理のない範囲でヒップリフトを8回程度。",
            check="次は全身が真横から映る動画で接地とリズムを確認。")
    candidates.sort(key=lambda item:-item[0])
    priorities={
        "接地・足を戻す":(
            "接地前に足を自然に下へ戻す動きを練習し、前方に足を投げ出しすぎる癖を確認します。",
            ["立った姿勢で、片方の膝を軽く前に上げる。","反対の腕を前に出し、上げた足を腰の近くへ戻す。","左右交互に2〜3歩ずつ前へ進み、リズムができたら軽く走り出す。"],
            "着地後に足をすばやく戻す感覚を10〜15mの力まない加速に持ち込む。",
            "足を無理に真下へ押しつけたり、つま先接地を強制したりしない。"),
        "左右の脚の動き":(
            "左右で異なる膝の動きを再確認し、連動とバランスを練習します。",
            ["腰を起こして、片足を軽く持ち上げる。","膝と反対側の腕を前へ出し、元の位置に戻す。","反対側も同じテンポで繰り返し、歩きながら行う。"],
            "同じリズムのまま10mの軽いランへつなげる。",
            "片方だけ高く上げようとせず、動きは痛みのない範囲。"),
        "脚の切り替え・リズム":(
            "足を切り替える一定のタイミングを練習して、走りのリズムを整えます。",
            ["小さく弾んで、膝と反対の腕を前へ。","右・右、左・左の順で軽く弾み、前へ進む。","弾む高さを小さくして左右交互のランへ切り替える。"],
            "同じ足音のリズムを保って短い区間を走る。",
            "無理に高く跳んだり、テンポを速くしすぎたりしない。"),
        "腕と脚の連動":(
            "左右の腕と脚の連動を確かめ、余計な肩の力を減らす練習です。",
            ["肩を下げてリラックスし、肘を楽に曲げる。","左右の腕を自然に前後へ振る。","交互に膝を上げ、反対側の腕の動きを合わせる。"],
            "軽い加速中も同じタイミングで腕を動かす。",
            "肩をすくめたり、腕を体の前で大きく交差させたりしない。"),
        "腕振り・肘の動き":(
            "腕を力まず動かす感覚を練習し、走るときの腕と上体のバランスを確認します。",
            ["肩の力を抜いて立ち、肘を楽に曲げる。","片方ずつ自然な幅で腕を前後に振る。","左右交互の腕振りを保ち、歩きから軽いランへ移る。"],
            "軽い加速でも肩がすくまないよう、自然な腕振りを試す。",
            "肘を決まった角度に固定せず、無理に大きく振らない。"),
        "上体・姿勢":(
            "上体を無理なく支える姿勢と、加速時に自然に起きる動きを確認します。",
            ["壁に手を軽く添えて姿勢を整える。","片方ずつ膝を小さく前に運ぶ。","壁から離れ、姿勢を保ったまま歩きから軽いランへ。"],
            "短い区間を徐々に加速し、頭と肩が自然に動くか確認。",
            "腰だけを曲げたり、背中を無理に反らせたりしない。"),
        "加速のつなぎ":(
            "出だしの一歩から走りへ切り替わる際の動きを練習します。",
            ["自然な歩きで腕を前後に振る。","少しずつ脚のテンポを上げる。","軽いランに移り、力まず最後まで進む。"],
            "短い加速を撮影し、最初の数歩からの変化を確認する。",
            "いきなり全力で走り出したり、最初の一歩を無理に広げたりしない。"),
        "接地リズムの維持":(
            "安定したリズムを短い走りに持ち込み、動きの再現性を高める練習です。",
            ["足首を軽く動かしながらその場で足踏み。","小さな歩幅で前へ進む。","足音をそろえたまま軽いランに切り替える。"],
            "同じテンポのまま10〜15mの軽い加速を試す。",
            "足首を固めたり、つま先だけで無理に弾んだりしない。"),
        "まずは走りの基本を確認":(
            "映像だけでは課題を特定できなかったため、走りの基本動作を確認します。",
            ["背すじを自然に伸ばして立つ。","膝と反対の腕をゆっくり前に出す。","左右をそろえながら軽いランへ移る。"],
            "次回は真横から撮影し、同じ区間を比較する。",
            "疲れてフォームが乱れたら休憩し、無理に繰り返さない。")
    }
    result=[]
    running_examples={
        "接地・足を戻す":("接地を意識した加速走",20,3,1,"2分","足を前へ投げ出さず、腰の近くへ自然に戻す。"),
        "左右の脚の動き":("左右のリズムをそろえる流し",30,2,1,"2分","左右の足音と脚の切り替えをそろえる。"),
        "脚の切り替え・リズム":("リズムを保つ加速走",20,2,2,"2分","最初の10mで徐々に加速し、後半もリズムを保つ。"),
        "腕と脚の連動":("腕と脚を合わせる流し",30,2,1,"2分","前半は腕の力を抜き、後半は同じテンポで走る。"),
        "腕振り・肘の動き":("リラックスした加速走",20,3,1,"2分","肘を楽に曲げ、肩をすくめずに加速する。"),
        "上体・姿勢":("姿勢を保つ立ちスタート",15,2,2,"2分","頭から腰まで自然に伸ばし、少しずつ加速する。"),
        "加速のつなぎ":("立ちスタートからの加速走",20,2,2,"2分","最初の数歩から徐々に速度を上げる。"),
        "接地リズムの維持":("一定リズムの流し",40,2,1,"2〜3分","楽な速さで入り、最後まで足音をそろえる。"),
        "まずは走りの基本を確認":("フォーム確認の流し",20,2,1,"2分","楽に走って横から撮影し、腕振りと着地を確認する。"),
    }
    for priority,drill in candidates[:3]:
        why,steps,transfer,avoid=priorities[drill["title"]]
        drill.update(why=why,practice_steps=steps,transfer=transfer,avoid=avoid)
        name,distance,reps,sets,rest,cue=running_examples[drill["title"]]
        drill["running"]=dict(name=name,distance=distance,reps=reps,sets=sets,rest=rest,
                              set_rest="3〜4分" if sets>1 else "",cue=cue)
        result.append(drill)
    return result


def posture_feedback(samples, side_view, condition):
    if not side_view:
        return dict(label="判定保留", message="横から撮ると、進行方向への上体の傾きが分かります。")
    valid = [(angle,direction) for angle,direction in samples
             if direction is not None and abs(direction)>.075]
    if len(valid)<max(8,len(samples)*.4):
        return dict(label="判定保留", message="足先と上体が見える横向きの動画で試してください。")
    direction = np.sign(np.median([d for _,d in valid]))
    if sum(d*direction>0 for _,d in valid)<.8*len(valid):
        return dict(label="判定保留", message="映像から走る方向を十分に特定できません。")
    signed = np.asarray([angle*direction for angle,_ in valid])
    forward = np.mean(signed>=5)
    if forward>=.75:
        label = "前傾を保てています"
        message = "上体が走る方向へ傾いた状態が続いています。"
    elif forward>=.35:
        label = "前傾が見られます"
        message = "上体が前に傾く場面と、起きる場面があります。"
    elif np.median(signed)<-5:
        label = "上体が後ろに傾き気味"
        message = "肩が腰より後ろに見えます。力まず自然に走ってみましょう。"
    else:
        label = "上体はほぼ直立"
        message = "加速後なら自然な姿勢です。スタート直後なら緩やかな前傾も確認しましょう。"
    if condition=="accel" and forward<.75:
        message = "加速中は体が少しずつ起きる動きも自然です。"
    return dict(label=label,message=message)


def stance_stride(samples,hz):
    """Estimate step length using the planted foot's motion relative to the hips."""
    if hz<12:
        return None
    valid = [s for s in samples if s is not None]
    if len(valid)<max(18,hz*1.5):
        return None
    arr = np.asarray(valid)
    forward = arr[:,7]
    reliable = abs(forward)>.075
    if reliable.sum()<max(8,len(arr)*.4):
        return None
    direction = np.sign(np.median(forward[reliable]))
    if np.mean(forward[reliable]*direction>0)<.75:
        return None
    # Ankle crossings give an approximate rate independent of camera translation.
    relative = (arr[:,1]-arr[:,3])/arr[:,6]
    smooth = np.convolve(np.pad(relative,1,mode="edge"),[.25,.5,.25],mode="valid")
    crossings=[]
    previous=0
    for i,v in enumerate(smooth):
        state=1 if v>.18 else -1 if v<-.18 else 0
        if state and previous and state!=previous:
            crossings.append(arr[i,0])
        if state:
            previous=state
    intervals=np.diff(crossings)
    intervals=intervals[(intervals>=.13)&(intervals<=.55)]
    if len(intervals)<4:
        return None
    period=float(np.median(intervals))
    compatible=intervals[abs(intervals-period)<.3*period]
    if len(compatible)<4:
        return None
    speed = stance_speed(arr,direction,hz)
    if speed is None:
        return None
    step=speed*period
    return round(step,1) if .25<=step<=3 else None


def stance_speed(arr,direction,hz):
    speeds=[]
    for a,b in zip(arr,arr[1:]):
        dt=b[0]-a[0]
        if not 0<dt<=1.6/hz:
            continue
        # Use only the same lower foot in consecutive frames.
        side_a=0 if a[2]>a[4] else 1
        side_b=0 if b[2]>b[4] else 1
        if side_a!=side_b or min(abs(a[2]-a[4])/a[6],abs(b[2]-b[4])/b[6])<.045:
            continue
        col=1+2*side_a
        velocity=-(b[col]*b[5]-a[col]*a[5])*direction/dt
        if .7<velocity<MAX_STEP_SPEED:
            speeds.append(velocity)
    if len(speeds)<6:
        return None
    median=float(np.median(speeds))
    stable=[v for v in speeds if abs(v-median)<=.45*median]
    if len(stable)<6:
        return None
    return float(np.median(stable))


def approximate_directional_steps(feet,hz,min_intervals=3):
    # Lower-ankle transitions approximate alternating contact times.
    valid=[f for f in feet if f is not None]
    minimum=max(12,hz*.6) if min_intervals==1 else max(18,hz*1.5)
    if hz<12 or len(valid)<minimum:
        return {}
    arr=np.asarray(valid)
    forward=arr[:,7]
    reliable=abs(forward)>.075
    if reliable.sum()<max(8,len(arr)*.4):
        return {}
    direction=np.sign(np.median(forward[reliable]))
    if np.mean(forward[reliable]*direction>0)<.75:
        return {}
    speed=stance_speed(arr,direction,hz)
    if speed is None:
        return {}
    intervals={0:[],1:[]}
    previous=None
    candidate=None
    for i in range(1,len(arr)-1):
        a,b,c=arr[i-1:i+2]
        if c[0]-a[0]>3.2/hz:
            previous=candidate=None
            continue
        height=(b[2]-b[4])/b[6]
        next_height=(c[2]-c[4])/c[6]
        if abs(height)<.04 or abs(next_height)<.04 or height*next_height<=0:
            continue
        side=0 if height>0 else 1
        # The lower foot should be moving back relative to the hips.
        col=1+2*side
        if -direction*(c[col]*c[5]-b[col]*b[5])<=0:
            continue
        if previous is None:
            candidate=(side,b[0])
        elif side!=previous and candidate is not None:
            dt=b[0]-candidate[1]
            if .13<=dt<=.55:
                intervals[previous].append(dt)
            candidate=(side,b[0])
        previous=side
    result={}
    for side,key in [(0,"left_to_right"),(1,"right_to_left")]:
        vals=intervals[side]
        if len(vals)<min_intervals:
            continue
        period=float(np.median(vals))
        consistent=[v for v in vals if abs(v-period)<=.3*period]
        if len(consistent)>=min_intervals:
            estimate=speed*float(np.median(consistent))
            if .25<=estimate<=3.0:
                result[key]=round(estimate,1)
    return result


def agreeing_step_estimates(image_steps,world_steps):
    """Return only values corroborated by both image displacement and 3D motion."""
    result={}
    for key,image in image_steps.items():
        world=world_steps.get(key)
        if world and abs(image-world)<=.18*max(image,world):
            result[key]=round((image+world)/2,2)
    return result


def world_foot_sample(t, world, pose):
    """Project AI world landmarks into the runner's sagittal plane."""
    if world is None or len(world)<33:
        return None
    if min(pose[i].visibility for i in (11,12,23,24,27,28))<.45:
        return None
    points=np.asarray([(p.x,p.y,p.z) for p in world],float)
    if not np.all(np.isfinite(points)):
        return None
    hip=points[23:25].mean(axis=0)
    shoulder=points[11:13].mean(axis=0)
    torso=float(np.linalg.norm(shoulder-hip))
    if not .2<=torso<=.75:
        return None
    lateral=(points[24]-points[23])[[0,2]]
    norm=np.linalg.norm(lateral)
    if norm<.08:
        return None
    axis=np.array([-lateral[1],lateral[0]])/norm
    toes=[]
    for heel,toe in [(29,31),(30,32)]:
        if min(pose[j].visibility for j in (heel,toe))>=.4:
            toes.append(float((points[toe]-points[heel])[[0,2]]@axis))
    if not toes or abs(np.median(toes))<.025:
        return None
    if len(toes)==2 and toes[0]*toes[1]<0:
        return None
    axis*=np.sign(np.median(toes))
    rel=points[[27,28]]-hip
    left,right=rel[:,[0,2]]@axis
    # Coordinates are already estimated metres, so the pixel conversion is 1.
    return (t,float(left),float(rel[0,1]),float(right),float(rel[1,1]),1.0,torso,.2)


def instant_foot_width(samples):
    """Report the visible fore-aft gap of two feet, not displacement between landings."""
    groups={"left_to_right":[],"right_to_left":[]}
    for sample in samples:
        if sample is None:
            continue
        t,lx,ly,rx,ry,scale,torso,forward = sample
        if abs(forward)<.075:
            continue
        gap=(rx-lx)*scale*np.sign(forward)
        if .08<=abs(gap)<=2.2:
            key="left_to_right" if gap>0 else "right_to_left"
            groups[key].append((abs(gap),t))
    result={}
    for key,values in groups.items():
        if not values:
            continue
        target=np.percentile([v for v,t in values],85)
        gap,t=min(values,key=lambda item:abs(item[0]-target))
        result[key]=dict(value=round(float(gap),1),time=round(float(t),2))
    return result


def stride_reason(foot_samples,world_samples,hz,side_view,directional):
    if len(directional)==2:
        return ""
    if hz<12:
        return "動画のコマ数が少なく、着地の瞬間を追えませんでした。"
    valid=max(sum(v is not None for v in foot_samples),sum(v is not None for v in world_samples))
    if valid<max(18,hz*1.5):
        return "両足が十分に見える時間が短いです。全身を大きく映して2秒以上走る場面を選んでください。"
    if not side_view:
        return "撮影方向や脚の重なりで着地を識別できません。真横から撮ると測定しやすくなります。"
    return "左右の着地間隔を一定の精度で検出できません。足元が隠れない場面を選んでください。"


def directional_disagreement(directional):
    left=directional.get("left_to_right")
    right=directional.get("right_to_left")
    return bool(left and right and abs(left-right)>.35 and max(left,right)>1.45*min(left,right))


def ground_contact_events(feet,positions,hz):
    """Find candidate planted-foot frames in camera-stabilized coordinates."""
    if hz<12:
        return []
    events=[]
    for i in range(1,min(len(feet),len(positions))):
        previous,current=feet[i-1:i+1]
        p,q=positions[i-1:i+1]
        if previous is None or current is None or p is None or q is None:
            continue
        dt=current[0]-previous[0]
        if not 0<dt<=1.6/hz or p[4]!=q[4]:
            continue
        if previous[7]*current[7]<=0 or min(abs(previous[7]),abs(current[7]))<.075:
            continue
        # A planted foot should be lower than the other foot and nearly stationary
        # after compensating for the camera's pan.
        side=0 if current[2]>current[4] else 1
        if (previous[2]-previous[4])*(current[2]-current[4])<=0:
            continue
        if min(abs(previous[2]-previous[4])/previous[6],abs(current[2]-current[4])/current[6])<.04:
            continue
        col=1+2*side
        x0=p[1]+previous[col]
        x1=q[1]+current[col]
        y0=previous[8]+previous[col+1]
        y1=current[8]+current[col+1]
        scale=(p[2]+q[2])/2
        if abs(x1-x0)*scale/dt>2.4 or abs(y1-y0)*scale/dt>3.0 or max(p[2],q[2])>1.25*min(p[2],q[2]):
            continue
        # Consecutive stable frames belong to the same contact, not extra steps.
        if events and events[-1][1]==side and events[-1][3]==q[4] and current[0]-events[-1][0]<.18:
            continue
        events.append((previous[0],side,i-1,q[4],float(np.sign(current[7]))))
    return events

def side_projection(world,pose):
    """Estimate the horizontal component of travel from the body's lateral axis."""
    if world is None or len(world)<33 or min(pose[i].visibility for i in (11,12,23,24))<.5:
        return None
    points=np.asarray([(p.x,p.z) for p in world],float)
    axes=points[[12,24]]-points[[11,23]]
    norms=np.linalg.norm(axes,axis=1)
    if not np.isfinite(axes).all() or min(norms)<.08:
        return None
    projections=np.abs(axes[:,1])/norms
    if abs(projections[0]-projections[1])>.25:
        return None
    return float(np.min(projections))


def confirmed_contact_distances(feet,positions,hz,events=None,projections=None):
    """Measure between consecutive planted feet in camera-stabilized coordinates."""
    if events is None:
        events=ground_contact_events(feet,positions,hz)
    lengths={0:[],1:[]}
    for a,b in zip(events,events[1:]):
        t0,side,i,segment,direction=a
        t1,next_side,j,next_segment,next_direction=b
        if side==next_side or segment!=next_segment or direction!=next_direction or not .13<=t1-t0<=.55:
            continue
        samples=positions[i:j+1]
        if any(p is None or p[4]!=segment for p in samples):
            continue
        if any(not 0<q[0]-p[0]<=1.6/hz for p,q in zip(samples,samples[1:])):
            continue
        scales=[p[2] for p in samples]
        if max(scales)>1.35*min(scales):
            continue
        projection=1.
        if projections is not None:
            views=[value for value in projections[i:j+1] if value is not None]
            if len(views)<.8*len(samples) or min(views)<.75:
                continue
            projection=float(np.median(views))
            if projection<.90:
                continue
        pelvis=sum((q[1]-p[1])*(p[2]+q[2])/2 for p,q in zip(samples,samples[1:]))
        if pelvis*direction<=.15:
            continue
        start,end=feet[i],feet[j]
        length=direction*(pelvis+end[1+2*next_side]*end[5]-start[1+2*side]*start[5])/projection
        if .25<=length<=3 and length/(t1-t0)<=MAX_STEP_SPEED:
            lengths[side].append((length,t0,t1,projection))

    result={}
    for side,key in [(0,"left_to_right"),(1,"right_to_left")]:
        values=lengths[side]
        if not values:
            continue
        median=float(np.median([value[0] for value in values]))
        stable=[value for value in values if abs(value[0]-median)<=.25*median]
        # One complete, checked landing interval is useful as a partial estimate.
        # If several were observed, retain the usual agreement requirement.
        if len(stable)<min(2,len(values)) or len(stable)<.6*len(values):
            continue
        median=float(np.median([value[0] for value in stable]))
        low=min(value[0] for value in stable)
        high=max(value[0] for value in stable)
        if high-low>.25*median:
            continue
        representative=min(stable,key=lambda value:abs(value[0]-median))
        result[key]=dict(value=round(median,2),count=len(stable),start=round(representative[1],2),end=round(representative[2],2),low=round(low,2),high=round(high,2))
        if projections is not None:
            result[key]["view_angle"]=round(math.degrees(math.acos(np.clip(representative[3],0,1))))
    return result


def integrated_contact_distances(feet,positions,hz,min_intervals=2):
    """Integrate corrected pelvis displacement and add each landing-foot offset."""
    if hz<12:
        return {}
    segments=[]
    segment=[]
    for f,p in zip(feet,positions):
        if f is None or p is None:
            continue
        if segment and (p[4]!=segment[-1][1][4] or f[0]-segment[-1][0][0]>2.2/hz):
            segments.append(segment)
            segment=[]
        segment.append((f,p))
    if segment:
        segments.append(segment)
    values={0:[],1:[]}
    for segment in segments:
        if len(segment)<5:
            continue
        events=[]
        previous=None
        for i in range(len(segment)-1):
            f,p=segment[i]
            nxt,_=segment[i+1]
            heights=(f[2]-f[4])/f[6],(nxt[2]-nxt[4])/nxt[6]
            if min(map(abs,heights))<.04 or heights[0]*heights[1]<=0:
                continue
            side=0 if heights[0]>0 else 1
            if previous is not None and side!=previous:
                events.append((i,side))
            previous=side
        for (a,side),(b,next_side) in zip(events,events[1:]):
            start,end=segment[a][0],segment[b][0]
            if side==next_side or not .13<=end[0]-start[0]<=.55:
                continue
            offsets=[]
            for j in range(a,b):
                p,q=segment[j][1],segment[j+1][1]
                if max(p[2],q[2])>1.3*min(p[2],q[2]):
                    break
                offsets.append((q[1]-p[1])*(p[2]+q[2])/2)
            if len(offsets)!=b-a:
                continue
            pelvis=sum(offsets)
            if abs(pelvis)<.25 or sum(x*pelvis>0 for x in offsets)<.7*len(offsets):
                continue
            foot_offset=end[1+2*next_side]*end[5]-start[1+2*side]*start[5]
            length=(pelvis+foot_offset)*np.sign(pelvis)
            if .25<=length<=3 and length/(end[0]-start[0])<=MAX_STEP_SPEED:
                values[side].append(length)
    result={}
    for side,key in [(0,"left_to_right"),(1,"right_to_left")]:
        lengths=values[side]
        if len(lengths)>=min_intervals:
            median=float(np.median(lengths))
            stable=[v for v in lengths if abs(v-median)<=.35*median]
            if len(stable)>=min_intervals:
                result[key]=round(float(np.median(stable)),1)
    return result


def directional_steps(feet,positions,hz,min_intervals=3):
    # Candidate contacts are changes of the lower ankle, confirmed on the next frame.
    if hz<12:
        return {}
    pairs = [(f,p) for f,p in zip(feet,positions) if f is not None and p is not None]
    events=[]
    previous=None
    for i in range(1,len(pairs)-1):
        f,p=pairs[i]
        prev,pp=pairs[i-1]
        nxt,np_=pairs[i+1]
        if max(f[0]-prev[0],nxt[0]-f[0])>1.6/hz or p[4]!=pp[4] or p[4]!=np_[4]:
            previous=None
            continue
        def lower(row):
            return 0 if row[2]>row[4] else 1
        j=lower(f)
        if min(abs(f[2]-f[4])/f[6],abs(nxt[2]-nxt[4])/nxt[6])<.06 or lower(nxt)!=j:
            continue
        if previous is not None and j!=previous:
            events.append((f[0],j,p[1]+f[1+2*j],f[5],p[4]))
        previous=j
    values={0:[],1:[]}
    for a,b in zip(events,events[1:]):
        if a[1]==b[1] or a[4]!=b[4] or not .12<=b[0]-a[0]<=.7:
            continue
        if max(a[3],b[3])>1.35*min(a[3],b[3]):
            continue
        delta=(b[2]-a[2])*(a[3]+b[3])/2
        if .25<=abs(delta)<=3 and abs(delta)/(b[0]-a[0])<=MAX_STEP_SPEED:
            values[a[1]].append(delta)
    result={}
    for side, key in [(0,"left_to_right"),(1,"right_to_left")]:
        group=values[side]
        if len(group)>=min_intervals:
            median=float(np.median(group))
            stable=[abs(x) for x in group if x*median>0 and abs(x-median)<=.30*abs(median)]
            if len(stable)>=min_intervals:
                result[key]=round(float(np.median(stable)),1)
    return result


def background_shift(previous, current, mask):
    """Estimate local camera movement from stationary scene features."""
    def fit(before,after):
        if len(before)<12:
            return None
        transform,inliers=cv2.estimateAffinePartial2D(before,after,method=cv2.RANSAC,
                                                     ransacReprojThreshold=2.5)
        if transform is None or inliers is None or inliers.sum()<12 or inliers.mean()<.55:
            return None
        if abs(transform[0,0]-1)>.09 or abs(transform[0,1])>.09:
            return None
        anchor=np.array([previous.shape[1]*.5,previous.shape[0]*.65])
        shift=transform[:,:2]@anchor+transform[:,2]-anchor
        return shift if np.linalg.norm(shift)<previous.shape[1]*.35 else None

    corners=cv2.goodFeaturesToTrack(previous,maxCorners=180,qualityLevel=.008,
                                    minDistance=7,mask=mask)
    if corners is not None and len(corners)>=12:
        moved,status,_=cv2.calcOpticalFlowPyrLK(previous,current,corners,None,
                                              winSize=(41,41),maxLevel=4)
        if moved is not None and status is not None:
            back,back_status,_=cv2.calcOpticalFlowPyrLK(current,previous,moved,None,
                                                     winSize=(41,41),maxLevel=4)
            if back is not None and back_status is not None:
                good=(status.ravel()==1)&(back_status.ravel()==1)&(
                    np.linalg.norm(corners.reshape(-1,2)-back.reshape(-1,2),axis=1)<2.0)
                shift=fit(corners[good].reshape(-1,2),moved[good].reshape(-1,2))
                if shift is not None:
                    return shift
    # Large pans can exceed optical flow's search radius. Match binary features instead.
    orb=cv2.ORB_create(nfeatures=400,fastThreshold=10)
    kp1,desc1=orb.detectAndCompute(previous,mask)
    kp2,desc2=orb.detectAndCompute(current,None)
    if desc1 is None or desc2 is None:
        return None
    matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
    matches=[]
    for pair in matcher.knnMatch(desc1,desc2,k=2):
        if len(pair)==2 and pair[0].distance<.78*pair[1].distance:
            matches.append(pair[0])
    if len(matches)<12:
        return None
    before=np.asarray([kp1[m.queryIdx].pt for m in matches],np.float32)
    after=np.asarray([kp2[m.trainIdx].pt for m in matches],np.float32)
    return fit(before,after)


def pose_metres_per_pixel(world, xy, pose=None):
    if world is None or len(world)<33:
        return None
    xyz = np.array([(p.x,p.y,p.z) for p in world])
    ratios = []
    for a,b in ((11,23),(12,24),(23,25),(24,26),(25,27),(26,28)):
        if pose is not None and min(pose[a].visibility,pose[b].visibility)<.5:
            continue
        delta = xyz[a]-xyz[b]
        image = np.linalg.norm(xy[a]-xy[b])
        length = np.linalg.norm(delta[:2])
        if image>12 and .12<length<.7 and abs(delta[2])<.45*np.linalg.norm(delta):
            ratios.append(length/image)
    if len(ratios)<3:
        return None
    median = float(np.median(ratios))
    if np.ptp(np.percentile(ratios,[20,80]))>.4*median:
        return None
    return median


def rhythm_step(run,hz):
    """Match repeated leg peaks without trusting the left/right pose labels."""
    if hz<18 or not run.view_projections or len(run.metric_positions)!=len(run.joints):
        return None
    times=run.times
    gap=[abs(float(j[27,0])-j[28,0])/max(1,p[2]) for j,p in zip(run.joints,run.positions)]
    peaks=[]
    for i in range(1,len(gap)-1):
        if gap[i]<.85 or gap[i]<max(gap[i-1],gap[i+1]) or run.positions[i][2]<16:
            continue
        if peaks and times[i]-times[peaks[-1]]<.13:
            if gap[i]>gap[peaks[-1]]:
                peaks[-1]=i
        else:
            peaks.append(i)
    groups=[]
    for a,b in zip(peaks,peaks[1:]):
        dt=times[b]-times[a]
        if not .155<=dt<=.4 or min(gap[a:b])>.52 or max(np.diff(times[a:b+1]))>1.8/hz:
            continue
        rows=[m for m in run.metric_positions[a:b+1] if m is not None]
        views=[v for v in run.view_projections[a:b+1] if v is not None]
        if len(rows)<max(4,.55*(b-a+1)) or len(views)<3 or np.median(views)<.78:
            continue
        if np.median([p[4] for p in run.positions[a:b+1]])>.43:
            continue
        t,x,scale,_,segment=np.array(rows).T
        if np.ptp(segment) or t[-1]-t[0]<dt*.6 or np.ptp(scale)>.42*np.median(scale):
            continue
        speed=np.diff(x)/np.diff(t)*np.median(scale)
        if np.max(abs(speed))>MAX_STEP_SPEED*1.45 or abs(sum(np.diff(x)))<.85*sum(abs(np.diff(x))):
            continue
        value=float((x[-1]-x[0])/(t[-1]-t[0])*np.median(scale)*dt)
        if not .25<=abs(value)<=min(3,MAX_STEP_SPEED*dt):
            continue
        if (not groups or groups[-1][-1][1]!=a or groups[-1][-1][4]!=segment[0]
                or abs(value-groups[-1][-1][2])>.3*abs(value)
                or abs(dt-groups[-1][-1][3])>.26*dt):
            groups.append([])
        groups[-1].append((a,b,value,dt,segment[0],float(np.median(views))))
    best=max(groups,key=len,default=[])
    if len(best)<2:
        return None
    first,last=best[0][0],best[-1][1]
    # Torso rotation alone cannot determine the track angle.
    # Use lateral travel in the most side-on part of the run.
    side=[row for row in best if row[5]>=.87]
    selected=side if len(side)>=2 else best
    values=[abs(row[2]) for row in selected]
    first,last=selected[0][0],selected[-1][1]
    return dict(value=round(float(np.median(values)),2),start=round(times[first],2),
                end=round(times[last],2),count=len(selected),rhythm=True,seconds=sum(row[3] for row in selected))


def push_motion(samples,torso):
    """Visible support motion only. No inference of force or power."""
    if len(samples)<3 or torso<=0:
        return None
    times,hip,foot,scale=np.array([(s[0],s[4],s[5],s[6]) for s in samples]).T
    dt=np.diff(times)
    if np.any(dt<=0) or times[-1]-times[0]<.05 or np.min(scale)<=0:
        return None
    unit=float(np.median(scale))
    if np.ptp(scale)>.3*unit or np.ptp(foot)*unit>.12:
        return None
    shifts=np.diff(hip)
    if abs(sum(shifts))<.85*sum(abs(shifts)) or np.max(abs(shifts)/dt)*unit>MAX_STEP_SPEED:
        return None
    if abs(sum(shifts))<.12*torso:
        return None
    low=max(range(len(samples)),key=lambda i:samples[i][2])
    rebound=None
    if 0<low<len(samples)-1 and samples[low][2]-samples[0][2]>=.04*torso:
        rebound=round(100*(samples[low][2]-samples[-1][2])/torso)
    return dict(travel=round(abs(sum(shifts))*unit*100),ms=round(1000*(times[-1]-times[0])),
                rebound=rebound)


def planted_leg(run,events,hz):
    """Keep one foot and camera segment. Never use an airborne knee angle."""
    if hz<20:
        return []
    scenes=[]
    for _,side,i,segment,direction in events:
        def point(k):
            if k<0 or k>=min(len(run.ground_samples),len(run.view_projections),len(run.joints)):
                return None
            f,m=run.ground_samples[k],run.metric_positions[k]
            if (not f or not m or m[4]!=segment or f[6]<18 or
                    (run.view_projections[k] or 0)<.72):
                return None
            return np.array([m[1]+f[1+2*side],f[8]+f[2+2*side]])
        anchor=point(i)
        if anchor is None:
            continue
        scale=run.positions[i][2]
        def planted(k):
            xy=point(k)
            if xy is None:
                return False
            f=run.ground_samples[k]
            return (abs(xy[0]-anchor[0])<=.22*scale and abs(xy[1]-anchor[1])<=.17*scale
                    and f[2+2*side]>=f[4-2*side]-.04*scale)
        if not planted(i+1):
            continue
        a=b=i
        while a>0 and run.times[i]-run.times[a-1]<=.12 and run.times[a]-run.times[a-1]<1.6/hz and planted(a-1):
            a-=1
        while b+1<len(run.times) and run.times[b+1]-run.times[a]<=.24 and run.times[b+1]-run.times[b]<1.6/hz and planted(b+1):
            b+=1
        before,after=point(a-1),point(b+1)
        landing=release=None
        if (before is not None and run.times[a]-run.times[a-1]<1.6/hz and
                (anchor[1]-before[1]>.08*scale or (anchor[0]-before[0])*direction>.35*scale)):
            j=run.joints[a].astype(float)
            gap=(j[27+side,0]-j[23:25,0].mean())*direction/run.positions[a][2]
            if abs(gap)<1.35:
                landing=dict(offset=round(100*gap),ahead=bool(gap>.35),time=round(run.times[a],3))
        if (after is not None and run.times[b+1]-run.times[b]<1.6/hz and
                point(b)[1]-after[1]>.13*scale and anchor[1]-after[1]>.17*scale
                and abs(after[0]-point(b)[0])<.65*scale):
            angles=[]
            for k in range(a,b+1):
                hip,knee,ankle=run.joints[k][[23+side,25+side,27+side]].astype(float)
                u,v=hip-knee,ankle-knee
                lens=np.array([np.linalg.norm(u),np.linalg.norm(v)])
                if min(lens)<.42*scale or max(lens)>1.4*scale:
                    break
                angles.append(float(np.degrees(np.arccos(np.clip(u@v/np.prod(lens),-1,1)))))
            if len(angles)==b-a+1 and min(angles)>=95 and max(abs(np.diff(angles)))<32:
                release=dict(angle=round(angles[-1]),gain=round(angles[-1]-min(angles)),
                             time=round(run.times[b],3))
        if landing or release:
            scenes.append(dict(landing=landing,release=release))
    return scenes


def support_review(run,events,hz):
    """Describe paired changes during a visible support, without diagnosing strength."""
    if hz<20:
        return None
    observations=[]
    for t,side,i,segment,_ in events:
        if i>=min(len(run.joints),len(run.view_projections)) or (run.view_projections[i] or 0)<.75:
            continue
        samples=[]
        for k in range(max(0,i-round(hz*.07)),min(len(run.times),i+round(hz*.08)+1)):
            f=run.ground_samples[k]
            m=run.metric_positions[k]
            if f is None or m is None or m[4]!=segment or f[6]<18 or abs(run.times[k]-t)>.085:
                continue
            if f[2+2*side]<f[4-2*side]-.04*f[6]:
                continue
            hip,knee,ankle=run.joints[k][[23+side,25+side,27+side]].astype(float)
            u,v=hip-knee,ankle-knee
            lengths=np.array([np.linalg.norm(u),np.linalg.norm(v)])
            if min(lengths)<.42*f[6] or max(lengths)>1.4*f[6]:
                continue
            angle=float(np.degrees(np.arccos(np.clip(u@v/np.prod(lengths),-1,1))))
            if not 95<=angle<=180:
                continue
            foot=m[1]+f[1+2*side]
            if abs(foot-run.metric_positions[i][1]-run.ground_samples[i][1+2*side])*m[2]>.14:
                continue
            samples.append((run.times[k],angle,f[8],lengths,m[1],foot,m[2]))
        if len(samples)<3 or max(np.diff([s[0] for s in samples]))>2.1/hz:
            continue
        if np.any(np.ptp([s[3] for s in samples],axis=0)>.22*run.positions[i][2]):
            continue
        first=samples[0]
        bottom=max(samples[1:],key=lambda s:s[2])
        drop=max(0,(bottom[2]-first[2])/run.positions[i][2])
        bend=first[1]-bottom[1]
        if drop>.32 or abs(bend)>40:
            continue
        support=push_motion(samples,run.positions[i][2])
        observations.append(dict(push=support,time=round(first[0],2),drop=round(100*drop),bend=round(bend),
                                 end=round(samples[-1][0],2),extend=round(samples[-1][1]-first[1])))
    return observations


def cycle_step(metrics, positions, views, hz):
    """Estimate travel between alternating leg extensions, not landing locations."""
    if hz < 12:
        return None
    peaks, estimates = [], []
    for m,p,v in zip(metrics,positions,views):
        if m is None or abs(m[3])<.42:
            continue
        if not peaks or peaks[-1][-1][0][3]*m[3]<0 or m[0]-peaks[-1][-1][0][0]>3.2/hz:
            peaks.append([])
        peaks[-1].append((m,p,v))
    for a,b in zip(peaks,peaks[1:]):
        if min(len(a),len(b))<3:
            continue
        def peak(group):
            return max(group,key=lambda item:abs(item[0][3]))[0]
        x,y=peak(a),peak(b)
        dt=y[0]-x[0]
        if x[3]*y[3]>=0 or not .15<=dt<=.43:
            continue
        rows=[(m,p,v) for m,p,v in zip(metrics,positions,views) if m and x[0]<=m[0]<=y[0]]
        angles=[v for m,p,v in rows if v is not None]
        if len(angles)<max(3,len(rows)*.5) or np.median(angles)<.76:
            continue
        if any(m[4]!=x[4] or p[2]<14 for m,p,v in rows) or np.median([p[4] for m,p,v in rows])>.45:
            continue
        arr=np.array([m for m,p,v in rows])
        scale=np.median(arr[:,2])
        if scale<=0 or np.ptp(arr[:,2])>.42*scale or np.max(np.diff(arr[:,0]))>3.2/hz:
            continue
        shifts=np.diff(arr[:,1])*scale
        if np.max(np.abs(shifts)/np.diff(arr[:,0]))>MAX_STEP_SPEED*1.5 or abs(sum(shifts))<.85*sum(abs(shifts)):
            continue
        length=abs(sum(shifts))
        if .25<=length<=3 and length/dt<=MAX_STEP_SPEED:
            estimates.append((float(length),x[0],y[0]))
    if not estimates:
        return None
    mid=float(np.median([e[0] for e in estimates]))
    good=[e for e in estimates if abs(e[0]-mid)<=.20*mid]
    if len(good)<=len(estimates)/2:
        return None
    value,start,end=min(good,key=lambda e:abs(e[0]-mid))
    return dict(value=round(value,2),start=round(start,2),end=round(end,2))


def automatic_stride(samples, hz):
    """Use alternating ankle crossings, corrected hip motion and AI metric scale."""
    if hz<12:
        return None
    segments = []
    segment = []
    for sample in samples:
        if sample is None:
            continue
        if segment and (sample[0]-segment[-1][0]>2.2/hz or sample[4]!=segment[-1][4]):
            if segment:
                segments.append(segment)
            segment = []
        if sample is not None:
            segment.append(sample)
    if segment:
        segments.append(segment)
    estimates = []
    for segment in segments:
        if len(segment)<hz*1.3:
            continue
        arr = np.asarray(segment)
        crossings = []
        previous = 0
        separation = np.convolve(np.pad(arr[:,3],1,mode="edge"),[.25,.5,.25],mode="valid")
        for i,value in enumerate(separation):
            state = 1 if value>.18 else -1 if value<-.18 else 0
            if state and previous and state!=previous:
                crossings.append(i)
            if state:
                previous = state
        lengths = []
        for left,right in zip(crossings,crossings[1:]):
            dt = arr[right,0]-arr[left,0]
            if not .12<=dt<=.7:
                continue
            scale_values = arr[left:right+1,2]
            scale = float(np.median(scale_values))
            if scale<=0 or np.ptp(scale_values)>.30*scale:
                continue
            length = (arr[right,1]-arr[left,1])*scale
            if .25<=abs(length)<=3.0 and abs(length)/dt<=MAX_STEP_SPEED:
                lengths.append(length)
        if len(lengths)<4:
            continue
        median = float(np.median(lengths))
        good = [abs(x) for x in lengths if x*median>0 and abs(x-median)<=.30*abs(median)]
        if len(good)>=4 and len(good)>=.7*len(lengths):
            estimates.extend(good)
    return round(float(np.median(estimates)),1) if len(estimates)>=4 else None


def estimate_steps(times, separation, hz):
    # Count alternating forward ankle positions in a sufficiently continuous side view.
    if hz<12 or len(times)<hz*2 or any(v is None for v in separation):
        return None
    if np.max(np.diff(times))>1.6/hz:
        return None
    values = np.asarray(separation)
    smooth = np.convolve(np.pad(values,1,mode="edge"),[.25,.5,.25],mode="valid")
    events = []
    previous = 0
    for t,v in zip(times,smooth):
        state = 1 if v>.18 else -1 if v<-.18 else 0
        if state and previous and state!=previous:
            events.append(t)
        if state:
            previous = state
    if len(events)<5:
        return None
    intervals = np.diff(events)
    if np.any(intervals<.12) or np.any(intervals>.7) or np.std(intervals)/np.mean(intervals)>.35:
        return None
    return dict(count=len(events)-1, start=round(events[0],2), end=round(events[-1],2))


def observations(poses,frame):
    # Duplicate poses can be returned by the detector for a single runner.
    found = []
    h,w = frame.shape[:2]
    for pose in poses:
        tracker = Tracker(np.mean([(pose[j].x,pose[j].y) for j in (11,12,23,24)],axis=0))
        match = tracker.select([pose],frame)
        if not match:
            continue
        pos,size,_ = tracker.last
        xy = match[1]
        torso = [11,12,23,24]
        duplicate = False
        for other,(_,points) in found:
            prev,scale,_ = other.last
            unit = min(size,scale)
            if np.linalg.norm(pos-prev) < .23*unit and np.median(
                    np.linalg.norm(xy[torso]-points[torso],axis=1)) < .32*unit:
                duplicate = True
                break
        if not duplicate:
            found.append((tracker,match))
    return sorted(found,key=lambda item:item[0].last[0][0])


def matches_target(obs,previous,predicted):
    center,size,_=obs.last
    scale=previous.last[1]
    return (.75<size/scale<1.33 and np.linalg.norm(center-predicted)<.62*scale
            and np.linalg.norm(obs.color-previous.color)<45)


def track_frame(runs,poses,frame,t,group):
    if not group:
        run = runs[0]
        match = run.tracker.select(poses,frame)
        if match:
            run.times.append(t)
            run.record(frame,match)
        return
    found = observations(poses,frame)
    costs = {}
    for i,run in enumerate(runs):
        tr = run.tracker
        dt = t-run.times[-1]
        if dt>1.8:
            tr.lost = True
            continue
        prev,size,velocity = tr.last
        predicted = prev+velocity*min(dt,.85)
        for j,(obs,_) in enumerate(found):
            pos,scale,_ = obs.last
            dist = np.linalg.norm(pos-predicted)/size
            ratio = scale/size
            color = np.linalg.norm(obs.color-tr.color)
            limit=min(2.4,.72+2.5*dt)
            # A fast camera pan can slightly exceed the prediction on a single
            # uninterrupted runner. Only relax it when no competing track or
            # observation exists, and appearance and scale remain consistent.
            if len(found)==1 and len(runs)==1 and dt<=.12 and .8<ratio<1.4 and color<30:
                limit=max(limit,1.0)
            if not .57<ratio<1.75 or dist>limit:
                continue
            if dt>.65 and (color>55 or not .72<ratio<1.4 or dist>1.45):
                continue
            if color>125 or (color>85 and (dt>.15 or dist>.38)):
                continue
            costs[i,j] = dist+.35*abs(math.log(ratio))+color/210+.6*dt
    used,assigned,uncertain = set(),set(),set()
    # Associate each observation at most once. Pause ambiguous tracks at crossings.
    for (i,j),score in sorted(costs.items(),key=lambda item:item[1]):
        if i in assigned or j in used:
            continue
        rivals = [(u,v) for (u,v),cost in costs.items()
                  if u not in assigned and v not in used and (u==i or v==j)
                  and (u,v)!=(i,j) and cost<=score+.13]
        if rivals:
            assigned.update([i]+[u for u,v in rivals])
            uncertain.update([j]+[v for u,v in rivals])
            used.update(uncertain)
            continue
        run = runs[i]
        tr = run.tracker
        obs,match = found[j]
        pos,scale,_ = obs.last
        prev,size,velocity = tr.last
        dt = max(.001,t-run.times[-1])
        tr.last = pos,.7*scale+.3*size,.55*(pos-prev)/dt+.45*velocity
        tr.color = .8*tr.color+.2*obs.color
        tr.lost = False
        run.times.append(t)
        run.record(frame,match)
        used.add(j)
        assigned.add(i)
    for j,(obs,match) in enumerate(found):
        if j in used or len(runs)>=100:
            continue
        run = Run(len(runs)+1,obs.point,t)
        run.tracker = obs
        run.times.append(t)
        run.record(frame,match)
        runs.append(run)


def retry_side_window(run,entry,path,start,hz,condition,deadline,region):
    """Recheck one promising interval without replacing the original tracking."""
    if entry["directional"] or (entry.get("cycle") or {}).get("rhythm") or condition=="other" or len(run.times)<hz or deadline-time.monotonic()<15:
        return
    times=np.array(run.times)
    quality=np.array([float(p[4]<.68 and p[2]>=18)*(v or 0)
                      for p,v in zip(run.positions,run.view_projections)])
    starts=np.arange(max(0,math.floor(times[0]*4)/4),times[-1]+1/hz-1.5+.001,.25)
    if not len(starts):
        return
    scores=[quality[(times>=t)&(times<t+1.5)].sum() for t in starts]
    best=int(np.argmax(scores))
    for index in (best,best-1,best+1):
        if not 0<=index<len(starts) or scores[index]<hz*.6 or deadline-time.monotonic()<15:
            continue
        offset=float(starts[index])
        if check_side_window(run,entry,path,start,offset,hz,condition,deadline,region):
            return


def check_side_window(run,entry,path,start,offset,hz,condition,deadline,region):
    try:
        candidates=analyze_video(path,None,None,start+offset,condition,min(deadline-5,time.monotonic()+12),
                                 end=start+offset+1.5,region=region)
    except (ValueError,TimeoutError,OSError):
        return
    original={round(t*hz):j for t,j in zip(run.times,run.joints)}
    matches=[]
    for candidate,track in candidates:
        distances=[]
        for t,joints in zip(track.times,track.joints):
            old=original.get(round((t+offset)*hz))
            if old is None:
                continue
            torso=[11,12,23,24]
            scale=np.linalg.norm(old[11]-old[23])
            if scale>10:
                distances.append(np.linalg.norm((old[torso]-joints[torso]).mean(axis=0))/scale)
        if len(distances)>=max(6,hz*.35) and np.percentile(distances,90)<.55:
            matches.append(candidate)
    if len(matches)!=1 or matches[0]["stride_disagreement"]:
        return
    measured=matches[0]
    if not measured["directional"]:
        if entry.get("cycle") or not measured.get("cycle"):
            return
        entry["cycle"]=dict(measured["cycle"])
        if entry["cycle"].get("rhythm"):
            entry["auto_stride"]=entry["cycle"]["value"]
        for key in ("start","end"):
            entry["cycle"][key]=round(entry["cycle"][key]+offset,2)
        entry["retry_window"]=round(offset,2)
        if measured["model_height"]:
            entry["model_height"]=measured["model_height"]
        return True
    entry["cycle"]=None
    for key in ("directional","direction_method","contacts","auto_stride","stride_disagreement","stride_reason","side_reference"):
        entry[key]=measured[key]
    entry["stride_uncertain"]=True
    entry["retry_window"]=round(offset,2)
    for contact in entry["contacts"].values():
        for key in ("start","end"):
            contact[key]=round(contact[key]+offset,2)
    if measured["model_height"]:
        entry["model_height"]=measured["model_height"]
    return True


def analyze_video(path, outpath, point, start, condition, deadline, fast=True, end=None, high_res=False, region=None, target=None):
    cap = cv2.VideoCapture(path)
    out = None
    group = point is None and target is None
    if target is not None:
        point=target
    runs = [] if group else [Run(1,point,0)]
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        w,h = [int(cap.get(i)) for i in (3,4)]
        if not 1<=fps<=240 or min(w,h)<16 or w*h>9000000:
            raise ValueError("動画を読み込めません。MP4で再試行してください。")
        crop=None
        if region is not None:
            x,y=region
            cw,ch=int(w*.6),int(h*.6)
            left=max(0,min(w-cw,int(x*w-cw/2)))
            top=max(0,min(h-ch,int(y*h-ch/2)))
            crop=(left,top,left+cw,top+ch)
            w,h=cw,ch
        total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start_frame=math.ceil(start*fps-1e-6)
        end_frame=min(total_frames,math.ceil(end*fps-1e-6)) if end is not None else total_frames
        if end is not None and (end>total_frames/fps+.25 or end_frame<=start_frame):
            raise ValueError("動画の長さに合わせてトリミング位置を選び直してください。")
        frame_limit=end_frame-start_frame
        duration=frame_limit/fps if total_frames>0 else 0
        short_clip = 0<duration<=2.5
        cap.set(cv2.CAP_PROP_POS_FRAMES,start_frame)
        # Preserve 30 fps normally and up to 60 fps in short clips, where a
        # single missed contact can remove the only usable step.
        step = max(1,math.ceil(fps/(60.1 if short_clip else 30.1))) if fast else 1
        def size(limit):
            return tuple(max(2,int(n*min(1,limit/max(w,h)))//2*2) for n in (w,h))
        shape = size(720)
        motion_shape=size(480)
        motion_scale=np.asarray(shape,float)/motion_shape
        if outpath is not None:
            out = cv2.VideoWriter(outpath,cv2.VideoWriter_fourcc(*"mp4v"),fps/step,shape)
            if not out.isOpened():
                raise RuntimeError()
        opts = vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,num_poses=3 if target is not None else 10)
        count = 0
        previous_gray = previous_mask = None
        camera_offset = np.zeros(2)
        camera_segment = 0
        target_center=None
        target_velocity=np.zeros(2)
        target_misses=0
        template=None
        with vision.PoseLandmarker.create_from_options(opts) as detector:
            i = 0
            while (end is None or i<frame_limit) and cap.grab():
                if time.monotonic()>deadline:
                    raise TimeoutError()
                if end is None and i>=fps*30:
                    raise ValueError("選択位置から30秒以内に切り取ってください。")
                i += 1
                if (i-1)%step:
                    continue
                ok,img = cap.retrieve()
                if not ok:
                    raise RuntimeError()
                if crop:
                    x0,y0,x1,y1=crop
                    img=img[y0:y1,x0:x1]
                frame = cv2.resize(img,shape)
                target_box=None
                target_matched=True
                if target is not None:
                    if target_center is None:
                        raw=np.asarray(target)*[w,h]
                        target_center=np.asarray([round(raw[0]/8)*8,int(raw[1])],float)
                    x,y=target_center.astype(int)
                    radius=max(4,round(min(w,h)*.014))
                    if template is None:
                        x=max(radius,min(w-radius,x));y=max(radius,min(h-radius,y))
                        template=img[y-radius:y+radius,x-radius:x+radius].copy()
                    else:
                        target_matched=False
                        previous_target=target_center.copy()
                        search=max(36,round(w*.075))
                        x0=max(0,x-search);y0=max(0,y-search)
                        x1=min(w,x+search);y1=min(h,y+search)
                        if x1-x0>=template.shape[1] and y1-y0>=template.shape[0]:
                            scores=cv2.matchTemplate(img[y0:y1,x0:x1],template,cv2.TM_SQDIFF_NORMED)
                            score,_,loc,_=cv2.minMaxLoc(scores)
                            if score<.23:
                                target_center=np.asarray([x0+loc[0]+radius,y0+loc[1]+radius])
                                target_matched=True
                                target_velocity=.55*target_velocity+.45*(target_center-previous_target)/(1+target_misses)
                                target_misses=0
                        if not target_matched:
                            target_misses+=1
                    x,y=target_center.astype(int)
                    cw,ch=min(w,max(100,int(w*.32))),min(h,max(100,int(h*.42)))
                    left=max(0,min(w-cw,x-cw//2));top=max(0,min(h-ch,y-ch//2))
                    target_box=(left,top,cw,ch)
                    small=img[top:top+ch,left:left+cw]
                else:
                    small = cv2.resize(img,size(1280)) if high_res or not fast else cv2.resize(frame,size(720 if short_clip else 480))
                rgb = mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(small,cv2.COLOR_BGR2RGB))
                detected = detector.detect_for_video(rgb,round((i-1)*1000/fps))
                poses = detected.pose_landmarks
                worlds = getattr(detected,"pose_world_landmarks",[])
                if target_box:
                    left,top,cw,ch=target_box
                    poses=[[SimpleNamespace(x=(p.x*cw+left)/w,y=(p.y*ch+top)/h,z=p.z,visibility=p.visibility)
                            for p in pose] for pose in poses]
                    run=runs[0]
                    candidates=[]
                    for index,pose in enumerate(poses):
                        center=np.mean([(pose[k].x*w,pose[k].y*h) for k in (11,12,23,24)],axis=0)
                        torso=np.linalg.norm(np.asarray([pose[11].x*w,pose[11].y*h])-np.asarray([pose[23].x*w,pose[23].y*h]))
                        distance=np.linalg.norm(center-target_center)
                        if min(pose[k].visibility for k in (11,12,23,24))>=.5 and torso>=8 and distance<max(15,torso*.75):
                            candidates.append((distance,index))
                    candidates.sort()
                    # Bridge a brief template dropout only with unique pose, colour and motion agreement.
                    if not target_matched and run.times and run.tracker.last is not None and count*step/fps-run.times[-1]<=.24:
                        tr=run.tracker
                        predicted=target_center+target_velocity*target_misses
                        recovered=[]
                        for j,pose in enumerate(poses):
                            obs=Tracker(predicted/[w,h])
                            if obs.select([pose],frame) and matches_target(obs,tr,predicted):
                                recovered.append((j,obs))
                        if len(recovered)==1:
                            j,obs=recovered[0]
                            target_center=obs.last[0]
                            target_misses=0
                            target_matched=True
                            candidates=[(0,j)]
                    if target_matched and candidates and (len(candidates)==1 or candidates[1][0]-candidates[0][0]>8):
                        index=candidates[0][1]
                        run.tracker.point=target_center/[w,h]
                        run.tracker.last=None
                        run.tracker.lost=False
                        track_frame(runs,[poses[index]],frame,count*step/fps,False)
                        if len(run.times)==1:
                            run.start=run.times[0]
                    # Missing or ambiguous frames remain unmeasured, with the same runner ID.
                else:
                    track_frame(runs,poses,frame,count*step/fps,group)
                gray = cv2.cvtColor(cv2.resize(frame,motion_shape),cv2.COLOR_BGR2GRAY)
                if previous_gray is not None:
                    shift = background_shift(previous_gray,gray,previous_mask)
                    if shift is None:
                        camera_segment += 1
                        camera_offset[:] = 0
                    else:
                        camera_offset += shift*motion_scale
                mask = np.full(gray.shape,255,np.uint8)
                for pose in poses:
                    points = np.asarray([(p.x*motion_shape[0],p.y*motion_shape[1]) for p in pose])
                    x0,y0 = np.clip(points.min(axis=0)-10,0,[motion_shape[0]-1,motion_shape[1]-1]).astype(int)
                    x1,y1 = np.clip(points.max(axis=0)+10,0,[motion_shape[0]-1,motion_shape[1]-1]).astype(int)
                    mask[y0:y1+1,x0:x1+1]=0
                previous_gray,previous_mask = gray,mask
                for run in runs:
                    if not run.times or run.times[-1]!=count*step/fps:
                        continue
                    sample = foot_sample = world_sample = ground_sample = projection = None
                    if len(worlds)==len(poses) and poses:
                        xy = run.joints[-1].astype(float)
                        pos = xy[[11,12,23,24]].mean(axis=0)
                        index = min(range(len(poses)),key=lambda j:np.linalg.norm(
                            pos-np.mean([(poses[j][k].x*shape[0],poses[j][k].y*shape[1]) for k in (11,12,23,24)],axis=0)))
                        world=worlds[index]
                        projection=side_projection(world,poses[index])
                        height_estimate=model_height_sample(world,poses[index])
                        if height_estimate is not None:
                            run.height_samples.append(height_estimate)
                            run.height_times.append(run.times[-1])
                        if len(world)>=33 and min(poses[index][k].visibility for k in (27,28))>=.4:
                            a,b=world[27],world[28]
                            gap=math.hypot(a.x-b.x,a.z-b.z)
                            if .08<=gap<=2.2:
                                run.instant_gaps.append((gap,run.times[-1]))
                        world_sample=world_foot_sample(run.times[-1],world,poses[index])
                        scale = pose_metres_per_pixel(worlds[index],xy,poses[index])
                        if scale is not None and run.ankle_separation[-1] is not None:
                            hip=xy[23:25].mean(axis=0)
                            rel=xy[[27,28]]-hip
                            fwd=run.forward_samples[-1][1]
                            if fwd is not None:
                                foot_sample=(run.times[-1],float(rel[0,0]),float(rel[0,1]),
                                             float(rel[1,0]),float(rel[1,1]),scale,run.positions[-1][2],fwd)
                                # Use the lowest visible heel or toe of each shoe for ground contacts.
                                if run.positions[-1][4]<.68 and min(poses[index][k].visibility for k in (29,30,31,32))>=.5:
                                    left=max((xy[29],xy[31]),key=lambda p:p[1])-hip
                                    right=max((xy[30],xy[32]),key=lambda p:p[1])-hip
                                    ground_sample=(run.times[-1],float(left[0]),float(left[1]),
                                                   float(right[0]),float(right[1]),scale,run.positions[-1][2],fwd,
                                                   float(hip[1]-camera_offset[1]))
                            sample=(run.times[-1],float(xy[23:25,0].mean()-camera_offset[0]),
                                    scale,run.ankle_separation[-1],camera_segment)
                    run.metric_positions.append(sample)
                    run.foot_samples.append(foot_sample)
                    run.ground_samples.append(ground_sample)
                    run.world_foot_samples.append(world_sample)
                    run.view_projections.append(projection)
                count += 1

                if target is None and not group and runs[0].tracker.lost:
                    break
        hz = fps/step
        if target is not None and runs[0].times:
            track_times=runs[0].times
            runs[0].tracker.lost=(track_times[0]>.2 or (count-1)/hz-track_times[-1]>.2
                                  or any(b-a>.2 for a,b in zip(track_times,track_times[1:])))
        entries = [r.summary(condition,hz) for r in runs if r.angles and
                   (not group or len(r.angles)>=3)]
        if group:
            entries = [entry for entry in entries if entry['detected']>=max(3,hz*.35) or entry['contacts']]
        if not entries:
            raise NoRunnerDetected("追跡できませんでした。全身が大きく映る場面を切り取るか、軽量化をオフにして再試行してください。")
        if outpath is None:
            return [(e,runs[e["number"]-1]) for e in entries]
        if fast and not short_clip and not high_res:
            for entry in sorted(entries,key=lambda e:-e["detected"])[:2]:
                retry_side_window(runs[entry["number"]-1],entry,path,start,hz,condition,deadline,region)
        for entry in entries:
            if not entry['ready']:
                continue
            track_start = entry['start']
            end = track_start+entry['duration']
            peers = [other['lean'] for other in entries if other['ready'] and other is not entry
                     and min(end,other['start']+other['duration'])-max(track_start,other['start'])
                     >= .8*max(entry['duration'],other['duration'])]
            if peers:
                entry['difference'] = round(entry['lean']-float(np.median(peers)),1)
                entry['peers'] = len(peers)
        # Render from the original frames only after deciding which runner to show.
        palette = ['#ffce36','#45eaff','#ff77c0','#98f450','#ff8755','#c6a0ff']
        tracks = []
        for e in entries:
            run = runs[e['number']-1]
            e['number'] = len(tracks)+1
            e['color'] = palette[len(tracks)%len(palette)]
            e['location'] = round(100*run.positions[0][0]/shape[0])
            color = tuple(bytes.fromhex(e['color'][1:])[::-1])
            tracks.append(({round(t*hz):xy for t,xy in zip(run.times,run.joints)},color))
        cap.release()
        cap = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES,start_frame)
        for k in range((count-1)*step+1):
            if time.monotonic()>deadline:
                raise TimeoutError()
            if not cap.grab():
                raise RuntimeError()
            if k%step:
                continue
            ok,img = cap.retrieve()
            if not ok:
                raise RuntimeError()
            if crop:
                x0,y0,x1,y1=crop
                img=img[y0:y1,x0:x1]
            frame = cv2.resize(img,shape)
            for number,(joints,color) in enumerate(tracks,1):
                idx=k//step
                if idx not in joints:
                    continue
                points = joints[idx]
                for u,v in POSE_CONNECTIONS:
                    cv2.line(frame,tuple(points[u]),tuple(points[v]),color,2,cv2.LINE_AA)
                center = tuple(points[[11,12,23,24]].mean(axis=0).astype(int))
                label = str(number)
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = .62 if number<100 else .45
                (tw,th),_ = cv2.getTextSize(label,font,scale,2)
                radius = max(14,tw//2+4)
                x = int(np.clip(center[0],radius,shape[0]-radius))
                y = int(np.clip(center[1],radius,shape[1]-radius))
                cv2.circle(frame,(x,y),radius,(18,28,39),-1,cv2.LINE_AA)
                cv2.circle(frame,(x,y),radius,color,2,cv2.LINE_AA)
                cv2.putText(frame,label,(x-tw//2,y+th//2),font,scale,(255,255,255),2,cv2.LINE_AA)
            out.write(frame)
        return dict(frame_count=count,frame_rate=hz,runners=entries,group=group,limit=len(runs)>=100,
                    phase={"start":"スタート","side":"一定速","accel":"加速"}.get(condition,"区間指定なし"))
    finally:
        cap.release()
        if out is not None:
            out.release()
