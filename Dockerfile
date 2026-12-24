FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libegl1 libgles2 libgbm1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONUNBUFFERED=1
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN python -c "import hashlib, pathlib, urllib.request; data=urllib.request.urlopen('https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite', timeout=60).read(); assert hashlib.sha256(data).hexdigest()=='0720bf247bd76e6594ea28fa9c6f7c5242be774818997dbbeffc4da460c723bb'; pathlib.Path('efficientdet_lite0.tflite').write_bytes(data)"
RUN python -c "from mediapipe.tasks.python import BaseOptions, vision; pose=vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path='pose_landmarker_lite.task'))); pose.close(); person=vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(base_options=BaseOptions(model_asset_path='efficientdet_lite0.tflite'),category_allowlist=['person'])); person.close(); print('Pose and person model initialization OK')"
CMD ["sh", "-c", "exec gunicorn --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:${PORT:-8000} app:app"]
