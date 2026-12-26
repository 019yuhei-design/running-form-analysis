"""Encode directly to browser-compatible MP4 without a second video pass."""

from contextlib import contextmanager
import shutil
import subprocess
import tempfile

import cv2


def output_size(quality):
    return (640,360) if quality=='fast' else (768,432)


@contextmanager
def video_encoder(destination,source,fps,quality='fast',audio_range=None):
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('MP4変換用のFFmpegが見つかりません。')
    size=output_size(quality)
    width,height=size
    audio_options=[] if audio_range is None else ['-ss',str(audio_range[0]),'-t',str(audio_range[1])]
    command=[ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pixel_format','bgr24',
        '-video_size',f'{width}x{height}','-framerate',str(fps),'-i','pipe:0',*audio_options,'-i',str(source),
        '-map','0:v:0','-map','1:a:0?','-c:v','libx264','-preset','ultrafast' if quality=='fast' else 'superfast',
        '-crf','22','-threads','1','-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',str(destination)]
    with tempfile.TemporaryFile() as errors:
        process=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=errors)
        def write(frame):
            if frame.shape[1::-1]!=size:
                frame=cv2.resize(frame,size,interpolation=cv2.INTER_AREA)
            process.stdin.write(frame.tobytes())
        try:
            yield write
        except BaseException:
            try:
                process.stdin.close()
            except OSError:
                pass
            process.terminate(); process.wait()
            raise
        else:
            process.stdin.close()
            if process.wait()!=0:
                errors.seek(0)
                raise RuntimeError('MP4を書き出せませんでした。')
