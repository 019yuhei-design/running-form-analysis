from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
import math
import os
import secrets
import shutil
import tempfile
import time

import cv2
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
    cap=cv2.VideoCapture(str(source))
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps=cap.get(cv2.CAP_PROP_FPS)
    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok,_=cap.read()
    cap.release()
    if not ok or count<2 or not math.isfinite(fps) or fps<=0 or width<1 or height<1:
        shutil.rmtree(folder,ignore_errors=True)
        return jsonify(error='動画を読み込めませんでした。'),400
    if count/fps>120:
        shutil.rmtree(folder,ignore_errors=True)
        return jsonify(error='2分以内の映像に切り出してからお試しください。'),400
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
            jobs[key].update(fields)


def run_job(key,item,anchors,mode,reference):
    try:
        update_job(key,state='processing',stage='選手を追跡中')
        paths=[]
        for i,runner in enumerate(anchors):
            found=track_athlete(item['source'],runner,item['count'],
                lambda fraction,i=i:update_job(key,progress=round((i+fraction)/len(anchors)*35)))
            if len(found)<max(2,item['count']*.20):
                raise ValueError(f'選手 {i+1} を十分に追跡できませんでした。別の時点でも囲んで再試行してください。')
            paths.append(interpolate(found,item['count']))
        update_job(key,stage='動画を生成中',progress=35)
        destination=item['folder']/(key+'.mp4')
        progress=lambda value:update_job(key,progress=min(99,round(35+value*.64)))
        if mode=='broadcast':
            export_broadcast(item['source'],destination,paths,progress)
        elif len(paths)==1:
            from natural_side import generate_natural
            generate_natural(item['source'],destination,paths[0],progress,reference)
        else:
            from group_natural import generate_group_natural
            generate_group_natural(item['source'],destination,paths,progress,reference)
        update_job(key,state='done',stage='完成',progress=100,result=destination)
    except Exception as error:
        app.logger.exception('RunView generation failed')
        update_job(key,state='error',stage='処理に失敗しました',error=str(error)[:350])
    finally:
        with lock:
            item['active']=False
            item['touched']=time.time()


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
        if mode not in ('natural','broadcast'):
            raise ValueError('出力モードを選んでください。')
        reference=min(item['count']-1,max(0,int(data.get('reference',0))))
    except (ValueError,TypeError,KeyError,OverflowError) as error:
        return jsonify(error=str(error) or '指定内容を確認してください。'),400
    with lock:
        if item['active']:
            return jsonify(error='この動画を処理中です。'),409
        if sum(row['state'] in ('queued','processing') for row in jobs.values())>=MAX_ACTIVE:
            return jsonify(error='処理が混み合っています。少し待って再試行してください。'),503
        key=secrets.token_urlsafe(24)
        item['active']=True
        item['touched']=time.time()
        jobs[key]={'state':'queued','progress':0,'stage':'処理待ち','upload':token}
    executor.submit(run_job,key,item,anchors,mode,reference)
    return jsonify(job=key)


@app.get('/api/jobs/<key>')
def job_status(key):
    with lock:
        job=jobs.get(key)
        if job is None:
            abort(404)
        data={field:job[field] for field in ('state','progress','stage','error') if field in job}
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
