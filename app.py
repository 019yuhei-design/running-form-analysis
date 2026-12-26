from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
import math
import os
import secrets
import shutil
import subprocess
import tempfile
import time

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file, abort
from race_view import MAX_RUNNERS, track_athlete
from video_core import interpolate, export_broadcast


app=Flask(__name__)
cv2.setNumThreads(1)
app.config['MAX_CONTENT_LENGTH']=120*1024*1024
ROOT=Path(os.environ.get('RUNVIEW_DATA_DIR',Path(tempfile.gettempdir())/'runview-web')).resolve()
ROOT.mkdir(parents=True,exist_ok=True)
ALLOWED={'.mp4','.mov','.m4v','.avi','.mkv','.webm'}
TTL=60*60*2
MAX_ACTIVE=4
lock=Lock()
detect_lock=Lock()
uploads={}
jobs={}
executor=ThreadPoolExecutor(max_workers=1)


def cleanup():
    now=time.time()
    with lock:
        expired=[token for token,item in uploads.items() if now-item['touched']>TTL and not item['active']]
        for token in expired:
            item=uploads.pop(token)
            shutil.rmtree(item['folder'],ignore_errors=True)
            for key in [k for k,v in jobs.items() if v['upload']==token]:
                jobs.pop(key,None)


@app.after_request
def response_headers(response):
    response.headers['X-Content-Type-Options']='nosniff'
    if request.path.startswith('/api/'):
        response.headers['Cache-Control']='no-store'
    return response


@app.get('/')
def index():
    return render_template('index.html')


@app.get('/health')
def health():
    return {'status':'ok'}


@app.errorhandler(413)
def too_large(_):
    return jsonify(error='動画は120MB以下にしてください。'),413


@app.post('/api/detect')
def detect():
    image=request.files.get('frame')
    if not image:
        return jsonify(error='動画の場面を取得できませんでした。'),400
    data=image.read(3*1024*1024+1)
    if len(data)>3*1024*1024:
        return jsonify(error='画像が大きすぎます。'),400
    frame=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
    if frame is None or max(frame.shape[:2])>1600:
        return jsonify(error='画像を読み込めませんでした。'),400
    with lock:
        if any(job['state']=='processing' for job in jobs.values()):
            return jsonify(error='動画を生成中です。少し待って再検出するか、手動で選択してください。'),429
    if not detect_lock.acquire(blocking=False):
        return jsonify(error='選手の検出中です。少し待ってから再試行してください。'),429
    try:
        # The still image is processed in memory and never retained.
        from people import detect_people
        people=detect_people(frame,MAX_RUNNERS,request.form.get('thorough')=='1')
        return jsonify(people=people,width=frame.shape[1],height=frame.shape[0])
    except Exception:
        app.logger.exception('Person detection failed')
        return jsonify(error='選手を検出できませんでした。手動指定も利用できます。'),500
    finally:
        detect_lock.release()


def video_metadata(source):
    cap=cv2.VideoCapture(str(source))
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps=cap.get(cv2.CAP_PROP_FPS)
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok,_=cap.read()
    cap.release()
    return count,fps,width,height,ok


def valid_metadata(metadata):
    count,fps,width,height,ok=metadata
    return ok and count>=2 and math.isfinite(fps) and 1<=fps<=240 and width>0 and height>0


def normalize_video(source):
    destination=source.parent/'normalized.mp4'
    command=['ffmpeg','-nostdin','-y','-loglevel','error','-i',str(source),
        '-map','0:v:0','-map','0:a:0?',
        '-vf',"fps=30,scale='min(1280,iw)':-2",'-c:v','libx264','-preset','ultrafast',
        '-threads','1','-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',str(destination)]
    subprocess.run(command,check=True,timeout=120,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    return destination


@app.post('/api/upload')
def upload():
    cleanup()
    file=request.files.get('video')
    if not file or Path(file.filename or '').suffix.lower() not in ALLOWED:
        return jsonify(error='MP4、MOVなどの動画を選んでください。'),400
    with lock:
        if len(uploads)>=24:
            return jsonify(error='現在動画が多いため、少し待ってから再試行してください。'),503
    token=secrets.token_urlsafe(24)
    folder=ROOT/token
    folder.mkdir()
    source=folder/('source'+Path(file.filename).suffix.lower())
    file.save(source)
    metadata=video_metadata(source)
    if not valid_metadata(metadata):
        try:
            source=normalize_video(source)
            metadata=video_metadata(source)
        except (OSError,subprocess.SubprocessError):
            shutil.rmtree(folder,ignore_errors=True)
            return jsonify(error='動画を変換できませんでした。MP4形式でお試しください。'),400
    if not valid_metadata(metadata):
        shutil.rmtree(folder,ignore_errors=True)
        return jsonify(error='動画を読み込めませんでした。'),400
    count,fps,width,height,_=metadata
    item={'source':source,'folder':folder,'count':count,'fps':fps,'width':width,'height':height,'active':False,'touched':time.time()}
    with lock:
        uploads[token]=item
    return jsonify(upload=token,frames=count,fps=fps,width=width,height=height,duration=count/fps)


def parse_anchors(data,item):
    runners=data.get('runners')
    if not isinstance(runners,list) or not 1<=len(runners)<=MAX_RUNNERS:
        raise ValueError('1～8人の選手を指定してください。')
    result=[]
    for runner in runners:
        if not isinstance(runner,list) or not runner or len(runner)>300:
            raise ValueError('選手の位置を指定してください。')
        anchors={}
        for anchor in runner:
            frame=int(anchor['frame'])
            x,y,w,h=[float(v) for v in anchor['box']]
            if not all(math.isfinite(v) for v in (x,y,w,h)) or not 0<=frame<item['count']:
                raise ValueError('選手の位置が無効です。')
            x=max(0,min(x,item['width']-1))
            y=max(0,min(y,item['height']-1))
            w=min(w,item['width']-x)
            h=min(h,item['height']-y)
            if w<8 or h<12:
                raise ValueError('選手の全身を囲んでください。')
            anchors[frame]=(x,y,w,h)
        result.append(anchors)
    return result


def update_job(key,**fields):
    with lock:
        if key in jobs:
            if 'progress' in fields:
                fields['progress']=max(jobs[key].get('progress',0),fields['progress'])
            jobs[key].update(fields)


def trim_video(source,destination,start,end,fps):
    duration=(end-start)/fps
    command=['ffmpeg','-nostdin','-y','-loglevel','error','-ss',str(start/fps),'-i',str(source),
        '-t',str(duration),'-map','0:v:0','-map','0:a:0?','-vf',f'fps={fps},scale=trunc(iw/2)*2:trunc(ih/2)*2',
        '-c:v','libx264','-preset','ultrafast','-threads','1','-pix_fmt','yuv420p','-c:a','aac',str(destination)]
    subprocess.run(command,check=True,timeout=150,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    metadata=video_metadata(destination)
    if not valid_metadata(metadata):raise ValueError('トリミングした動画を読み込めませんでした。')
    return metadata


def run_job(key,item,anchors,mode,reference,quality,trim):
    original=item
    trimmed=None
    try:
        start,end=trim
        if trim!=(0,item['count']):
            update_job(key,state='processing',stage='指定した範囲を切り出し中')
            trimmed=item['folder']/(key+'-trim.mp4')
            count,fps,width,height,_=trim_video(item['source'],trimmed,start,end,item['fps'])
            sx=width/item['width']; sy=height/item['height']
            anchors=[{min(count-1,round((frame-start)*fps/item['fps'])):tuple(value*(sx if i%2==0 else sy) for i,value in enumerate(box)) for frame,box in runner.items()} for runner in anchors]
            reference=min(count-1,round((reference-start)*fps/item['fps']))
            item={**item,'source':trimmed,'count':count,'fps':fps,'width':width,'height':height}
        update_job(key,state='processing',stage='選手を追跡中')
        paths=[]
        window=None
        if mode in ('natural','profile'):
            radius=round(item['fps']*(2 if quality=='fast' else 2.5))
            window=(max(0,reference-radius),min(item['count'],reference+radius+1))
        expected=(window[1]-window[0]) if window else item['count']
        for i,runner in enumerate(anchors):
            update_job(key,stage=f'選手の追跡中 ({i+1}/{len(anchors)})')
            found=track_athlete(item['source'],runner,item['count'],
                lambda fraction,i=i:update_job(key,progress=round((i+fraction)/len(anchors)*35)),window,mode!='broadcast' or quality=='fast')
            if len(found)<max(2,expected*.18) and (mode!='broadcast' or quality=='fast'):
                found=track_athlete(item['source'],runner,item['count'],lambda _:None,window,False)
            if len(found)<max(2,expected*.18):
                raise ValueError(f'選手 {i+1} を十分に追跡できませんでした。別の時点でも囲んで再試行してください。')
            paths.append(interpolate(found,item['count']))
        update_job(key,stage='動画を生成中',progress=35)
        destination=item['folder']/(key+'.mp4')
        progress=lambda value:update_job(key,progress=min(99,round(35+value*.64)))
        output_mode=mode
        if mode=='profile':
            from video_core import profile_section
            update_job(key,stage='真横に近い場面を探しています')
            section,refined_paths=profile_section(item['source'],paths,window,progress)
            update_job(key,stage='横向きの走りをつないで合成中')
            first,last=section
            for path,refined in zip(paths,refined_paths):
                path[first:last]=refined
            if len(paths)==1:
                from natural_side import generate_natural
                generate_natural(item['source'],destination,paths[0],lambda p:progress(45+p*.55),reference,quality,section)
            else:
                from group_natural import generate_group_natural
                generate_group_natural(item['source'],destination,paths,lambda p:progress(45+p*.55),reference,quality,section)
        if mode=='natural':
            try:
                if len(paths)==1:
                    from natural_side import generate_natural
                    generate_natural(item['source'],destination,paths[0],progress,reference,quality)
                else:
                    from group_natural import generate_group_natural
                    generate_group_natural(item['source'],destination,paths,progress,reference,quality)
            except (RuntimeError,ValueError):
                app.logger.info('Side-view generation unavailable; using original footage tracking',exc_info=True)
                update_job(key,stage='別の角度の映像に対応するため実写追尾に切替中')
                output_mode='broadcast'
                if window!=(0,item['count']):
                    paths=[]
                    for runner in anchors:
                        found=track_athlete(item['source'],runner,item['count'],fast=quality=='fast')
                        if len(found)<max(2,item['count']*.18) and quality=='fast':
                            found=track_athlete(item['source'],runner,item['count'],fast=False)
                        if len(found)<max(2,item['count']*.18):
                            raise ValueError('選手を十分に追跡できませんでした。別の場面で選び直してください。')
                        paths.append(interpolate(found,item['count']))
        if output_mode=='broadcast':
            export_broadcast(item['source'],destination,paths,progress,quality)
        update_job(key,state='done',stage='完成',progress=100,result=destination,output_mode=output_mode)
    except Exception as error:
        app.logger.exception('RunView generation failed')
        update_job(key,state='error',stage='処理に失敗しました',error=str(error)[:350])
    finally:
        if trimmed is not None:
            try:trimmed.unlink(missing_ok=True)
            except OSError:app.logger.warning('Temporary trimmed video could not be removed',exc_info=True)
        with lock:
            original['active']=False
            original['touched']=time.time()


@app.post('/api/generate')
def generate():
    data=request.get_json(silent=True) or {}
    token=data.get('upload')
    if not isinstance(token,str):
        return jsonify(error='動画を選択してください。'),400
    with lock:
        item=uploads.get(token)
    if item is None:
        return jsonify(error='動画の有効期限が切れました。選び直してください。'),404
    try:
        anchors=parse_anchors(data,item)
        mode=data.get('mode','natural')
        if mode not in ('natural','broadcast','profile'):
            raise ValueError('出力モードを選んでください。')
        quality=data.get('quality','fast')
        if quality not in ('fast','smooth'):
            raise ValueError('画質を選んでください。')
        reference=min(item['count']-1,max(0,int(data.get('reference',0))))
        trim=data.get('trim',[0,item['count']])
        if not isinstance(trim,list) or len(trim)!=2:raise ValueError('トリミング範囲を確認してください。')
        start,end=map(int,trim)
        if not 0<=start<end<=item['count'] or end-start<2 or (end-start)/item['fps']>120.05:
            raise ValueError('2分以内のトリミング範囲を指定してください。')
        trim=(start,end)
        anchors=[{frame:box for frame,box in runner.items() if start<=frame<end} for runner in anchors]
        if any(not runner for runner in anchors):raise ValueError('トリミング範囲内で選手を指定してください。')
        reference=max(start,min(end-1,reference))
    except (ValueError,TypeError,KeyError,OverflowError) as error:
        return jsonify(error=str(error) or '指定内容を確認してください。'),400
    signature=(mode,quality,reference,trim,tuple(tuple(sorted(runner.items())) for runner in anchors))
    with lock:
        for existing_key,existing in jobs.items():
            if existing['upload']!=token or existing.get('signature')!=signature:
                continue
            if existing['state'] in ('queued','processing') or (existing['state']=='done' and existing.get('result') and existing['result'].is_file()):
                item['touched']=time.time()
                return jsonify(job=existing_key)
        if item['active']:
            return jsonify(error='この動画を処理中です。'),409
        if sum(row['state'] in ('queued','processing') for row in jobs.values())>=MAX_ACTIVE:
            return jsonify(error='処理が混み合っています。少し待って再試行してください。'),503
        key=secrets.token_urlsafe(24)
        item['active']=True
        item['touched']=time.time()
        jobs[key]={'state':'queued','progress':0,'stage':'処理待ち','upload':token,'signature':signature}
    executor.submit(run_job,key,item,anchors,mode,reference,quality,trim)
    return jsonify(job=key)


@app.get('/api/jobs/<key>')
def job_status(key):
    with lock:
        job=jobs.get(key)
        if job is None:
            abort(404)
        data={field:job[field] for field in ('state','progress','stage','error','output_mode') if field in job}
    if data['state']=='done':
        data['video']='/api/result/'+key
    return jsonify(data)


@app.get('/api/result/<key>')
def result(key):
    with lock:
        job=jobs.get(key)
        path=job.get('result') if job and job['state']=='done' else None
    if path is None or not path.is_file():
        abort(404)
    return send_file(path,mimetype='video/mp4',as_attachment=request.args.get('download')=='1',
        download_name='runview.mp4',conditional=True,max_age=0)


if __name__=='__main__':
    app.run(host=os.environ.get('RUNVIEW_HOST','127.0.0.1'),port=int(os.environ.get('PORT',8000)),threaded=True)
