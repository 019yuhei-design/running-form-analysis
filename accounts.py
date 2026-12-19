"""Optional cross-device run history. A random access code is the account credential."""
import hashlib
import json
import math
import os
import re
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager

from flask import Blueprint, current_app, jsonify, request

accounts = Blueprint("accounts", __name__, url_prefix="/account")
COOKIE = "sprint_account"
CODE = re.compile(r"[A-Za-z0-9_-]{32}")
MAX_RECORDS = 500
MAX_ACCOUNTS = 1000
SCHEMA = (
    "CREATE TABLE IF NOT EXISTS sprint_accounts (id TEXT PRIMARY KEY, nickname TEXT NOT NULL)",
    """CREATE TABLE IF NOT EXISTS sprint_runs (
        account_id TEXT NOT NULL REFERENCES sprint_accounts(id) ON DELETE CASCADE,
        id TEXT NOT NULL, created BIGINT NOT NULL, payload TEXT NOT NULL,
        PRIMARY KEY(account_id,id))""",
)


@contextmanager
def database():
    test_path = current_app.config.get("SYNC_TEST_DATABASE")
    if test_path:
        with sqlite3.connect(test_path) as conn:
            conn.execute("PRAGMA foreign_keys=ON")
            def execute(sql, args=()):
                return conn.execute(sql.replace("%s", "?"), args)
            for sql in SCHEMA:
                execute(sql)
            yield execute
        conn.close()
    else:
        import psycopg
        with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=6) as conn:
            for sql in SCHEMA:
                conn.execute(sql)
            yield conn.execute


def configured():
    return bool(os.getenv("DATABASE_URL") or current_app.config.get("SYNC_TEST_DATABASE"))


def digest(code):
    return hashlib.sha256(code.encode("ascii")).hexdigest()


def account_id():
    code = request.cookies.get(COOKIE, "")
    return digest(code) if CODE.fullmatch(code) else None


def json_data():
    if not request.is_json or not 0 < (request.content_length or 0) <= 8192:
        return None
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else None


def authenticate(response, code):
    response.set_cookie(COOKIE, code, max_age=365*86400, httponly=True,
                        secure=request.is_secure or bool(os.getenv("RENDER")),
                        samesite="Strict", path="/account")
    return response


@accounts.before_request
def availability():
    if not configured():
        return jsonify(error="同期は現在準備中です。"), 503
    if request.method in ("POST", "DELETE"):
        origin = request.headers.get("Origin")
        if origin and origin not in (request.host_url.rstrip("/"),
                                     "https://"+request.host):
            return jsonify(error="リクエストを確認できません。"), 403


@accounts.errorhandler(Exception)
def handle_error(exc):
    current_app.logger.error("Account operation failed: %s", type(exc).__name__)
    return jsonify(error="同期に接続できません。時間をおいて再試行してください。"), 503


@accounts.post("/register")
def register():
    data = json_data()
    nickname = data.get("nickname", "") if data else ""
    if not isinstance(nickname, str) or not 1<=len(nickname.strip())<=32:
        return jsonify(error="ニックネームを1〜32文字で入力してください。"), 400
    code = secrets.token_urlsafe(24)
    with database() as execute:
        if execute("SELECT COUNT(*) FROM sprint_accounts").fetchone()[0]>=MAX_ACCOUNTS:
            return jsonify(error="試用版のアカウント上限に達しました。"),409
        execute("INSERT INTO sprint_accounts(id,nickname) VALUES (%s,%s)",
                (digest(code),nickname.strip()))
    return authenticate(jsonify(nickname=nickname.strip(),code=code),code)


@accounts.post("/login")
def login():
    data = json_data()
    code = data.get("code", "") if data else ""
    if not isinstance(code,str) or not CODE.fullmatch(code):
        return jsonify(error="登録時のアクセスコードを確認してください。"), 401
    with database() as execute:
        row = execute("SELECT nickname FROM sprint_accounts WHERE id=%s",(digest(code),)).fetchone()
    if not row:
        return jsonify(error="アクセスコードが見つかりません。"), 401
    return authenticate(jsonify(nickname=row[0]),code)


@accounts.post("/logout")
def logout():
    response=jsonify(ok=True)
    response.delete_cookie(COOKIE,path="/account",samesite="Strict")
    return response


@accounts.get("/status")
def status():
    if not account_id():
        return jsonify(nickname=None)
    with database() as execute:
        row=execute("SELECT nickname FROM sprint_accounts WHERE id=%s",(account_id(),)).fetchone()
    return jsonify(nickname=row[0] if row else None)


def number(value, low, high):
    return (float(value) if isinstance(value,(float,int)) and not isinstance(value,bool)
            and math.isfinite(value) and low<=value<=high else None)


def clean_record(data):
    if not data:
        return None
    phase = data.get("phase")
    if phase not in ("加速中","一定の速さ","区間指定なし","未指定","加速","一定速"):
        phase = "区間指定なし"
    method=data.get("method")
    if method not in ("電動計時","手動計測","動画計測"):
        method=None
    posture=data.get("posture")
    if posture not in ("前傾を保てています","前傾が見られます","上体はほぼ直立","上体が後ろに傾き気味","判定保留"):
        posture=None
    metrics={
        "phase":phase,"method":method,"posture":posture,
        "distance":number(data.get("distance"),1,100000),
        "seconds":number(data.get("seconds"),.01,86400),
        "stride":number(data.get("stride"),.01,100),
        "left":number(data.get("left"),.01,10),
        "right":number(data.get("right"),.01,10),
        "lean":number(data.get("lean"),0,180),
        "strideEstimated":bool(data.get("strideEstimated")),
        "leftMeasured":data.get("leftMeasured") is True,
        "rightMeasured":data.get("rightMeasured") is True,
        "strideUncertain":data.get("strideUncertain") is True,
    }
    if (metrics["distance"] is None)!=(metrics["seconds"] is None):
        return None
    return metrics


@accounts.get("/runs")
def runs():
    aid=account_id()
    if not aid:
        return jsonify(error="ログインしてください。"),401
    with database() as execute:
        if not execute("SELECT 1 FROM sprint_accounts WHERE id=%s",(aid,)).fetchone():
            return jsonify(error="ログインしてください。"),401
        rows=execute("SELECT id,created,payload FROM sprint_runs WHERE account_id=%s ORDER BY created DESC,id DESC",(aid,)).fetchall()
    return jsonify(records=[dict(json.loads(payload),uid=uid,created=created) for uid,created,payload in rows])


@accounts.post("/runs")
def add_run():
    aid=account_id()
    record=clean_record(json_data())
    if not aid:
        return jsonify(error="ログインしてください。"),401
    if record is None:
        return jsonify(error="入力値を確認してください。"),400
    uid=uuid.uuid4().hex
    now=int(time.time()*1000)
    with database() as execute:
        if not execute("SELECT 1 FROM sprint_accounts WHERE id=%s",(aid,)).fetchone():
            return jsonify(error="ログインしてください。"),401
        if execute("SELECT COUNT(*) FROM sprint_runs WHERE account_id=%s",(aid,)).fetchone()[0]>=MAX_RECORDS:
            return jsonify(error="保存上限です。記録をダウンロードして整理してください。"),409
        execute("INSERT INTO sprint_runs(account_id,id,created,payload) VALUES (%s,%s,%s,%s)",
                (aid,uid,now,json.dumps(record,ensure_ascii=False)))
    return jsonify(uid=uid,created=now,**record)


@accounts.delete("/runs/<uid>")
def delete_run(uid):
    aid=account_id()
    if not aid or not re.fullmatch(r"[0-9a-f]{32}",uid):
        return jsonify(error="記録を確認できません。"),400
    with database() as execute:
        execute("DELETE FROM sprint_runs WHERE account_id=%s AND id=%s",(aid,uid))
    return jsonify(ok=True)


@accounts.delete("/profile")
def delete_account():
    aid=account_id()
    if not aid:
        return jsonify(error="ログインしてください。"),401
    with database() as execute:
        execute("DELETE FROM sprint_accounts WHERE id=%s",(aid,))
    return logout()
