FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libgl1 libegl1 libgles2 libgbm1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PYTHONUNBUFFERED=1
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN python -c "from mediapipe.tasks.python import BaseOptions, vision; options=vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path='pose_landmarker_lite.task')); detector=vision.PoseLandmarker.create_from_options(options); detector.close(); print('Pose model initialization OK')"
CMD ["sh", "-c", "exec gunicorn --workers 1 --threads 4 --timeout 180 --bind 0.0.0.0:${PORT:-8000} app:app"]
