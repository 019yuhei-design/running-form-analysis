"""Estimate body landmarks and render an orthographic side-view animation."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision


MODEL = Path(__file__).with_name('pose_landmarker_lite.task')
SIZE = (960, 540)


def region(frame, box):
    x, y, w, h = box
    side = max(w, h) * 1.65
    transform = np.float32([[512 / side, 0, 256 - (x+w/2)*512/side],
                            [0, 512 / side, 256 - (y+h/2)*512/side]])
    return cv2.warpAffine(frame, transform, (512, 512), borderMode=cv2.BORDER_CONSTANT)


def pose_inside_region(landmarks,box):
    if box is None:
        return True
    torso=[landmarks[i] for i in (11,12,23,24) if landmarks[i].visibility>=.3]
    if len(torso)<2:
        return False
    _,_,w,h=box
    side=max(w,h)*1.65
    center_x=np.mean([p.x for p in torso]); center_y=np.mean([p.y for p in torso])
    return abs(center_x-.5)<=w*.65/side+.035 and abs(center_y-.5)<=h*.65/side+.035


def estimate(source, boxes, progress, window=None, sample_rate=18, image_points=None):
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first,last=window or (0,total)
    first=max(0,min(first,total)); last=max(first,min(last,total))
    poses = [None]*first
    cap.set(cv2.CAP_PROP_POS_FRAMES,first)
    stride=max(1,round(fps/sample_rate))
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        min_pose_detection_confidence=.35,
        min_pose_presence_confidence=.35,
        min_tracking_confidence=.45,
    )
    try:
        with vision.PoseLandmarker.create_from_options(options) as detector:
            for i in range(first,last):
                ok, frame = cap.read()
                if not ok:
                    break
                if (i-first)%stride and i!=last-1:
                    poses.append(None)
                    continue
                if boxes is not None:
                    frame = region(frame, boxes[i])
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), round(i*1000/fps))
                if result.pose_world_landmarks and result.pose_landmarks and pose_inside_region(result.pose_landmarks[0],None if boxes is None else boxes[i]):
                    landmarks = result.pose_world_landmarks[0]
                    points = np.array([[p.x, p.y, p.z] for p in landmarks])
                    visible = np.array([p.visibility for p in landmarks])
                    poses.append((points, visible))
                    if image_points is not None:
                        xy=np.array([[p.x,p.y] for p in result.pose_landmarks[0]])
                        x,y,w,h=boxes[i]
                        image_points[i]=(xy-.5)*max(w,h)*1.65+[x+w/2,y+h/2]
                else:
                    poses.append(None)
                if i % 5 == 0:
                    progress(70 * (i-first+1)/max(last-first, 1))
    finally:
        cap.release()
    if len(poses)<total:
        poses.extend([None]*(total-len(poses)))
    return poses, fps


def prepare(poses, fps):
    valid = np.array([i for i, pose in enumerate(poses) if pose is not None])
    if len(valid) == 0:
        raise ValueError('選手の姿勢を検出できませんでした。選手を囲み直してください。')
    n = len(poses)
    points = np.array([poses[i][0] for i in valid])
    confidence = np.array([poses[i][1] for i in valid])
    # Estimate the heading from the anatomical left/right hips and shoulders.
    # Orthographic projection then looks along the person's left/right axis.
    lateral = .7*(points[:, 24]-points[:, 23]) + .3*(points[:, 12]-points[:, 11])
    headings = np.unwrap(np.arctan2(lateral[:, 2], lateral[:, 0]))
    times = np.arange(n)
    heading = np.interp(times, valid, headings)
    heading = np.convolve(np.pad(heading, 4, mode='edge'), np.ones(9)/9, mode='valid')
    filled = np.empty((n, 33, 3))
    quality = np.empty((n, 33))
    for j in range(33):
        quality[:, j] = np.interp(times, valid, confidence[:, j])
        for axis in range(3):
            series = np.interp(times, valid, points[:, j, axis])
            filled[:, j, axis] = np.convolve(np.pad(series, 1, mode='edge'), [.2, .6, .2], mode='valid')
    center = (filled[:, 23]+filled[:, 24])/2
    filled -= center[:, None, :]
    forward = np.stack([-np.sin(heading), np.zeros(n), np.cos(heading)], axis=1)
    depth_axis = np.stack([np.cos(heading), np.zeros(n), np.sin(heading)], axis=1)
    horizontal = np.einsum('nkd,nd->nk', filled, forward)
    depth = np.einsum('nkd,nd->nk', filled, depth_axis)
    vertical = filled[:, :, 1]
    # Keep a constant body scale across the clip and use a stable hip-centered view.
    torso = np.linalg.norm((filled[:, 11]+filled[:, 12])/2, axis=1)
    scale = 100 / max(.2, float(np.median(torso[valid])))
    screen = np.stack([480 + horizontal*scale, 270 + vertical*scale], axis=2)
    insertion = np.searchsorted(valid, times)
    before = valid[np.clip(insertion-1, 0, len(valid)-1)]
    after = valid[np.clip(insertion, 0, len(valid)-1)]
    distance = np.minimum(np.abs(times-before), np.abs(times-after))
    available = distance <= max(2, round(fps*.18))
    return screen, depth, quality, available


def render(points, depth, quality, available, time, total):
    frame = np.full((540, 960, 3), (27, 23, 19), dtype=np.uint8)
    for x in range(40, 960, 40):
        cv2.line(frame, (x, 86), (x, 490), (38, 33, 29), 1)
    for y in range(90, 490, 40):
        cv2.line(frame, (40, y), (920, y), (38, 33, 29), 1)
    cv2.putText(frame, 'RUNVIEW / 3D SIDE VIEW', (34, 40), cv2.FONT_HERSHEY_SIMPLEX, .75, (235, 234, 226), 2, cv2.LINE_AA)
    cv2.putText(frame, 'AI ESTIMATED MOTION', (35, 66), cv2.FONT_HERSHEY_SIMPLEX, .4, (148, 158, 156), 1, cv2.LINE_AA)
    cv2.putText(frame, f'{time:05.2f} s', (825, 42), cv2.FONT_HERSHEY_SIMPLEX, .65, (233, 234, 226), 1, cv2.LINE_AA)
    cv2.line(frame, (40, 270), (920, 270), (52, 51, 48), 1, cv2.LINE_AA)
    if available:
        p = np.round(points).astype(int)
        # Each limb is drawn in depth order. Near and far limbs have distinct hues.
        limbs = [(11, 13, 11), (13, 15, 8), (12, 14, 11), (14, 16, 8),
                 (23, 25, 15), (25, 27, 11), (24, 26, 15), (26, 28, 11),
                 (27, 31, 8), (28, 32, 8), (15, 19, 7), (16, 20, 7)]
        shoulder = tuple(np.round((p[11]+p[12])/2).astype(int))
        hip = tuple(np.round((p[23]+p[24])/2).astype(int))
        head = tuple(np.round((p[7]+p[8]+p[0])/3).astype(int))
        back, front = [], []
        for limb in sorted(limbs, key=lambda t: (depth[t[0]]+depth[t[1]])/2, reverse=True):
            (back if (depth[limb[0]]+depth[limb[1]])/2 > 0 else front).append(limb)
        for layer, color in [(back, (119, 115, 91)), (front, (215, 197, 119))]:
            if layer is front:
                cv2.line(frame, shoulder, hip, (204, 191, 167), 30, cv2.LINE_AA)
                cv2.circle(frame, hip, 17, (204, 191, 167), -1, cv2.LINE_AA)
                cv2.line(frame, shoulder, head, (204, 191, 167), 11, cv2.LINE_AA)
                cv2.circle(frame, head, 19, (204, 191, 167), -1, cv2.LINE_AA)
                cv2.circle(frame, tuple(p[0]), 5, (204, 191, 167), -1, cv2.LINE_AA)
            for a, b, thickness in layer:
                actual_color = color if min(quality[a], quality[b]) >= .4 else tuple(int(c*.65) for c in color)
                cv2.line(frame, tuple(p[a]), tuple(p[b]), actual_color, thickness, cv2.LINE_AA)
                cv2.circle(frame, tuple(p[a]), max(5, thickness//2), actual_color, -1, cv2.LINE_AA)
                cv2.circle(frame, tuple(p[b]), max(4, thickness//2), actual_color, -1, cv2.LINE_AA)
    else:
        cv2.putText(frame, 'POSE NOT DETECTED', (340, 270), cv2.FONT_HERSHEY_SIMPLEX, .7, (180, 185, 180), 2, cv2.LINE_AA)
    cv2.rectangle(frame, (35, 508), (925, 512), (69, 68, 61), -1)
    cv2.rectangle(frame, (35, 508), (35+round(890*time/max(total, .01)), 512), (215, 197, 119), -1)
    return frame


def export_side_view(source, destination, boxes=None, progress=lambda n: None):
    poses, fps = estimate(source, boxes, progress)
    projected, depth, quality, available = prepare(poses, fps)
    with tempfile.TemporaryDirectory() as folder:
        temporary = str(Path(folder)/'side.mp4')
        writer = cv2.VideoWriter(temporary, cv2.VideoWriter_fourcc(*'mp4v'), fps, SIZE)
        if not writer.isOpened():
            raise RuntimeError('MP4を作成できませんでした。')
        try:
            for i in range(len(poses)):
                writer.write(render(projected[i], depth[i], quality[i], available[i], i/fps, len(poses)/fps))
                if i % 5 == 0:
                    progress(70+25*(i+1)/len(poses))
        finally:
            writer.release()
        if shutil.which('ffmpeg'):
            result = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', temporary,
                                     '-i', str(source), '-map', '0:v:0', '-map', '1:a:0?',
                                     '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '19',
                                     '-c:a', 'aac', '-movflags', '+faststart', str(destination)], capture_output=True)
            if result.returncode:
                raise RuntimeError(result.stderr.decode(errors='replace'))
        else:
            shutil.copyfile(temporary, destination)
    progress(100)
    return sum(p is not None for p in poses), len(poses)
