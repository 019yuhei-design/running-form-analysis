import os
import subprocess
import uuid

from flask import Flask, request, render_template, url_for, Response
import analysis


# =====================================
# フォルダ設定
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
OUTPUT_DIR = os.path.join(BASE_DIR, "private")

ALLOWED_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =====================================
# Flask設定
# =====================================

app = Flask(__name__)
from accounts import accounts
app.register_blueprint(accounts)

# 最大アップロードサイズ：120MB
app.config["MAX_CONTENT_LENGTH"] = 120 * 1024 * 1024


# =====================================
# トップ画面
# =====================================

@app.route("/")
def index():
    return render_template("index.html")


# =====================================
# Googleなどの検索エンジン向け設定
# =====================================

# Public ownership proof for IndexNow, served at the site root.
INDEXNOW_KEY = "56e2a000f3ac4e1abda83ce70699e0df"


@app.get(f"/{INDEXNOW_KEY}.txt")
def indexnow_proof():
    return Response(INDEXNOW_KEY, content_type="text/plain; charset=utf-8",
                    headers={"X-Robots-Tag": "noindex"})


@app.route("/robots.txt")
def robots_txt():
    content = """User-agent: *
Allow: /
Disallow: /analyze
Disallow: /video/
Disallow: /feedback
Disallow: /account/
Sitemap: https://sprintnavi.onrender.com/sitemap.xml
"""
    return Response(content, mimetype="text/plain")


@app.route("/sitemap.xml")
def sitemap_xml():
    content = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
  <url>
    <loc>https://sprintnavi.onrender.com/</loc>
    <changefreq>weekly</changefreq>
    <priority>1.0</priority>
  </url>
  <url><loc>https://sprintnavi.onrender.com/guide</loc></url>
</urlset>
"""
    return Response(content, mimetype="application/xml")


# =====================================

import time
import tempfile
import threading
import secrets
import hashlib
import shutil
from pathlib import Path
from flask import abort, send_from_directory
import imageio_ffmpeg
import psutil

root = Path(OUTPUT_DIR)
ttl = 1800
secret = secrets.token_hex(32)


def cleanup():
    while True:
        for folder in Path(UPLOAD_DIR).glob("runner-*"):
            try:
                if not folder.is_symlink() and time.time()-folder.stat().st_mtime>=ttl:
                    shutil.rmtree(folder)
            except OSError:
                pass
        for file in root.glob("*.mp4"):
            try:
                if time.time()-file.stat().st_mtime>=ttl:
                    file.unlink()
            except OSError:
                pass
        time.sleep(60)


threading.Thread(target=cleanup,daemon=True).start()


@app.after_request
def private(response):
    response.headers["Cache-Control"]="private, no-store"
    if request.path.startswith(("/video/","/analyze","/feedback","/account/")):
        response.headers["X-Robots-Tag"]="noindex, nofollow"
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers["Referrer-Policy"]="no-referrer"
    return response


@app.route("/video/<uuid:key>", methods=["GET","POST"])
def video(key):
    path = root/(key.hex+".mp4")
    if not secrets.compare_digest(request.cookies.get("clip_"+key.hex,""),hashlib.sha256((secret+key.hex).encode()).hexdigest()) or not path.exists() or time.time()-path.stat().st_mtime>=ttl:
        abort(404)
    if request.method=="POST":
        path.unlink(missing_ok=True)
        return "削除しました"
    return send_from_directory(root,path.name,conditional=True)


@app.errorhandler(413)
def large(_):
    return "合計120MB以内で再試行してください。",413


@app.get("/guide")
def guide():
    return render_template("guide.html")


TOPICS = ("走者の番号が変わる","走者を検出できない","解析が遅い","動画が再生できない",
          "説明が分かりにくい","操作が難しい","ドリルが役立った","分析が役立った","練習例を増やしてほしい")


@app.context_processor
def feedback_choices():
    return dict(feedback_topics=TOPICS)


@app.post("/feedback")
def feedback():
    if not request.is_json or not 0<(request.content_length or 0)<=1024:
        abort(400)
    data = request.get_json(silent=True)
    if not isinstance(data,dict) or set(data)!={"rating","topic","page"}:
        abort(400)
    if (data["rating"] not in ("良かった","ふつう","困った") or
        data["topic"] not in ("",*TOPICS) or data["page"] not in ("トップ","結果")):
        abort(400)
    if request.cookies.get("feedback_wait"):
        return "少し時間をおいてから送信してください。",429
    # Only fixed choices are logged. No form text, media, or runner details.
    print("SPRINT_FEEDBACK",data["page"],data["rating"],data["topic"] or "指定なし",flush=True)
    response=app.make_response(("ok",200))
    response.set_cookie("feedback_wait","1",max_age=60,httponly=True,samesite="Strict",
                        secure=request.is_secure or bool(os.getenv("RENDER")))
    return response


@app.post("/analyze")
def analyze():
    files = request.files.getlist("videos")
    if not 1<=len(files)<=4:
        return "動画は1〜4本選んでください。",400
    results = []
    deadline = time.monotonic()+210
    jobs=[]
    for i,f in enumerate(files):
        targets=request.form.get(f"target{i}","").split(";")
        if len(targets)>1 and (len(files)!=1 or request.form.get("analysis_kind")!="same"
                               or len(set(targets))!=len(targets) or not all(targets)):
            return "比較する選手を選び直してください。",400
        jobs.extend((i,f,target,n) for n,target in enumerate(targets))
    if len(jobs)>4:
        return "選手は4人まで指定できます。",400
    for i,f,target,selection in jobs:
        row = dict(name=f.filename,selection=selection+1 if len(jobs)>len(files) else None)
        results.append(row)
        key = uuid.uuid4()
        final = root/(key.hex+".mp4")
        try:
            ext = Path(f.filename).suffix.lower()
            if ext not in ALLOWED_EXTS:
                raise ValueError("対応していない動画形式です。")
            try:
                start=float(request.form.get(f"start{i}","0"))
                if not 0<=start<=3600:
                    raise ValueError()
            except ValueError:
                raise ValueError("開始位置を選び直してください。")
            end_text=request.form.get(f"end{i}","").strip()
            end=None
            if end_text:
                try:
                    end=float(end_text)
                    if not start<end<=start+30.001:
                        raise ValueError()
                except ValueError:
                    raise ValueError("トリミングの開始・終了位置を30秒以内で選び直してください。")
            pb=request.form.get(f"pb{i}","").strip() if not selection else ""
            if pb:
                try:
                    seconds=float(pb)
                    if not 8<=seconds<=120:
                        raise ValueError()
                except ValueError:
                    raise ValueError("100mの持ちタイムは秒で入力してください。例 11.99")
                row["pb"]=seconds
            goal=request.form.get(f"goal{i}","").strip() if not selection else ""
            if goal:
                try:
                    goal_seconds=float(goal)
                    if not 8<=goal_seconds<=120:
                        raise ValueError()
                except ValueError:
                    raise ValueError("100mの目標タイムは秒で入力してください。例 11.80")
                row["goal"]=goal_seconds
            height_text=request.form.get(f"height{i}","").strip() if not selection else ""
            if height_text:
                try:
                    height=float(height_text)
                    if not 100<=height<=230:
                        raise ValueError()
                except ValueError:
                    raise ValueError("身長は100〜230cmの数値で入力してください。")
                row["height_cm"]=round(height,1)
            with tempfile.TemporaryDirectory(dir=UPLOAD_DIR,prefix="runner-") as folder:
                src = str(Path(folder)/("input"+ext))
                tmp = str(Path(folder)/"temp.mp4")
                if selection:
                    f.stream.seek(0)
                f.save(src)
                begin,cpu = time.monotonic(),time.process_time()
                compact_fps=request.form.get(f"compact_fps{i}")
                compact_range=None
                if compact_fps:
                    try:
                        rate=float(compact_fps)
                        if not 12<=rate<=60.5:
                            raise ValueError()
                    except ValueError:
                        raise ValueError("軽量化した動画のコマ数を確認できません。元の動画で再試行してください。")
                    source_start=request.form.get(f"source_start{i}")
                    source_end=request.form.get(f"source_end{i}")
                    if source_start is not None or source_end is not None:
                        try:
                            original_start,original_end=float(source_start),float(source_end)
                            if not 0<=original_start<=3600 or not 0<original_end-original_start<=30.01:
                                raise ValueError()
                        except (TypeError,ValueError):
                            raise ValueError("軽量化した動画のトリミング位置を確認できません。")
                        compact_range=(original_start,original_end)
                    # Browser recorders produce variable-timestamp media. Normalize
                    # its frame rate so OpenCV can use consistent landing times.
                    normalized=str(Path(folder)/"normalized.mp4")
                    subprocess.run([shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe(),
                        "-loglevel","error","-i",src,"-t","30","-vf",f"fps={rate:.2f}",
                        "-c:v","libx264","-preset","ultrafast","-threads","1","-pix_fmt","yuv420p","-an",normalized],
                        timeout=max(.01,deadline-time.monotonic()),check=True)
                    src=normalized
                    row["compacted"]=True
                fast=request.form.get("mode")!="detail"
                condition=request.form.get(f"condition{i}")
                region=None
                if request.form.get(f"zoom{i}"):
                    try:
                        x,y=map(float,request.form[f"zoom{i}"].split(","))
                        if not (0<=x<=1 and 0<=y<=1):
                            raise ValueError()
                        region=(x,y)
                    except ValueError:
                        raise ValueError("遠距離の拡大位置を選び直してください。")
                options={"region":region} if region else {}
                if target:
                    try:
                        tx,ty=map(float,target.split(","))
                        if not 0<=tx<=1 or not 0<=ty<=1 or region:
                            raise ValueError()
                    except ValueError:
                        raise ValueError("追跡する選手の位置を選び直してください。")
                    options["target"]=(tx,ty)
                distant=request.form.get(f"distance_mode{i}")=="on"
                if distant:
                    options["high_res"]=True
                try:
                    metrics = analysis.analyze_video(src,tmp,None,start,condition,deadline,fast,end=end,**options)
                except analysis.NoRunnerDetected:
                    if not fast or distant or target or deadline-time.monotonic()<30:
                        raise
                    metrics = analysis.analyze_video(src,tmp,None,start,condition,deadline,fast,end=end,high_res=True,**options)
                    row["retried_tracking"]=True
                if compact_range:
                    row.update(trim_start=round(compact_range[0],2),trim_end=round(compact_range[1],2))
                elif end is not None:
                    row.update(trim_start=round(start,2),trim_end=round(end,2))
                subprocess.run([shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe(),
                    "-loglevel","error","-i",tmp,"-c:v","libx264","-preset","ultrafast","-threads","1",
                    "-pix_fmt","yuv420p","-movflags","+faststart","-an",str(final)],
                    timeout=max(.01,deadline-time.monotonic()),check=True)
                row.update(metrics,key=key.hex,video_url=url_for("video",key=key),
                           elapsed=round(time.monotonic()-begin,2),cpu=round(time.process_time()-cpu,2),
                           rss=round(psutil.Process().memory_info().rss/1048576))
        except ValueError as exc:
            row["error"]=str(exc)
        except (TimeoutError,subprocess.TimeoutExpired):
            row["error"]="時間切れです。短い動画で再試行してください。"
        except Exception:
            app.logger.exception("Analysis failed")
            row["error"]="解析できません。短いMP4で再試行してください。"
        finally:
            if "error" in row:
                final.unlink(missing_ok=True)
    response = app.make_response(render_template("result.html",results=results))
    for row in results:
        if "key" in row:
            response.set_cookie("clip_"+row["key"],hashlib.sha256((secret+row["key"]).encode()).hexdigest(),max_age=ttl,httponly=True,samesite="Strict",secure=request.is_secure or bool(os.getenv("RENDER")))
    return response


if __name__=="__main__":
    app.run(port=5002)
