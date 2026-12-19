#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import math

import cv2
import numpy as np
import mediapipe as mp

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
        good = f"{at:.2f}秒付近では、体幹の傾きの変化幅が{spread:.1f}°。上体の角度をほぼ一定に保てています。"
    elif len(windows)>1 and worst[0]-spread>=3:
        good = f"{at:.2f}秒付近は、今回の中で上体の角度が比較的安定した区間です。傾きの変化幅は{spread:.1f}°でした。"
    else:
        good = "この映像だけでは、上体の安定した区間を特定できませんでした。"
        at = None
    check = None
    if coach.get('demo')=='march':
        goal = "左右で膝の動く幅に差が映っています。まず足踏みで左右のリズムをそろえ、逆側から撮っても同じ差が出るか確かめよう。"
    elif condition=='accel':
        goal = "加速で上体が起きるのは自然です。歩きから走りに移るとき、足のリズムが急に途切れないか確認しよう。"
    elif len(windows)>1 and worst[0]>=10 and worst[0]-spread>=3:
        check = worst[1]
        goal = f"{check:.2f}秒付近で傾きの変化幅が{worst[0]:.1f}°に広がりました。加速やカメラの揺れの影響もあります。同じ速さの区間で肩に力が入っていないか見比べよう。"
    elif coach.get('demo')=='skip':
        goal = "上体に力を入れず、スキップから走りに移っても左右の足音が一定か確かめよう。"
    else:
        goal = "足踏みから軽く走り出して、左右の足音がそろうか試そう。次は真横から全身を撮ると脚の動きも見比べられます。"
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
        self.angles = []
        self.samples = []
        self.positions = []
        self.joints = []
        self.times = []
        self.ankle_separation = []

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

    def summary(self,condition,hz):
        n = len(self.angles)
        ready = n>=max(8,hz)
        lo,mid,hi = np.percentile(self.angles,[10,50,90])
        coach = coaching(self.samples,condition,n,hz)
        steps = estimate_steps(self.times,self.ankle_separation,hz) if condition in ("side","accel") else None
        return dict(steps=steps,tips=feedback(self.angles,self.times,hz,condition,coach),
                    number=self.number,start=round(self.start,2),duration=round(self.times[-1]-self.start+1/hz,2),
                    lost=self.tracker.lost,detected=n,ready=ready,
                    lean=round(float(mid),1),spread=round(float(hi-lo),1),
                    coach=coach)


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
            if not .57<ratio<1.75 or dist>min(2.4,.72+2.5*dt):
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


def analyze_video(path, outpath, point, start, condition, deadline, fast=True):
    cap = cv2.VideoCapture(path)
    out = None
    group = point is None
    runs = [] if group else [Run(1,point,0)]
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        w,h = [int(cap.get(i)) for i in (3,4)]
        if not 1<=fps<=240 or min(w,h)<16 or w*h>9000000:
            raise ValueError("動画を読み込めません。MP4で再試行してください。")
        cap.set(cv2.CAP_PROP_POS_MSEC,start*1000)
        step = max(1,math.ceil(fps/24)) if fast else 1
        def size(limit):
            return tuple(max(2,int(n*min(1,limit/max(w,h)))//2*2) for n in (w,h))
        shape = size(720)
        out = cv2.VideoWriter(outpath,cv2.VideoWriter_fourcc(*"mp4v"),fps/step,shape)
        if not out.isOpened():
            raise RuntimeError()
        opts = vision.PoseLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO,num_poses=10)
        count = 0
        with vision.PoseLandmarker.create_from_options(opts) as detector:
            i = 0
            while cap.grab():
                if time.monotonic()>deadline:
                    raise TimeoutError()
                if i>=fps*30:
                    raise ValueError("選択位置から30秒以内に切り取ってください。")
                i += 1
                if (i-1)%step:
                    continue
                ok,img = cap.retrieve()
                if not ok:
                    raise RuntimeError()
                frame = cv2.resize(img,shape)
                small = cv2.resize(frame,size(480 if fast or not count else 720))
                rgb = mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(small,cv2.COLOR_BGR2RGB))
                poses = detector.detect_for_video(rgb,round((i-1)*1000/fps)).pose_landmarks
                track_frame(runs,poses,frame,count*step/fps,group)
                count += 1

                if not group and runs[0].tracker.lost:
                    break
        hz = fps/step
        entries = [r.summary(condition,hz) for r in runs if r.angles and
                   (not group or len(r.angles)>=max(3,hz*.35))]
        if not entries:
            raise ValueError("追跡できませんでした。全身が大きく映る場面で試してください。")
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
        cap.set(cv2.CAP_PROP_POS_MSEC,start*1000)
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
        return dict(runners=entries,group=group,limit=len(runs)>=100,
                    phase={"side":"一定速","accel":"加速"}.get(condition,"区間指定なし"))
    finally:
        cap.release()
        if out is not None:
            out.release()
