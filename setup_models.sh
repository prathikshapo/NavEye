#!/usr/bin/env bash
set -e

mkdir -p models
cd models

echo "[1/3] Downloading COCO class names..."
curl -L -o coco.names https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names

echo "[2/3] Downloading YOLOv4-Tiny config and weights..."
curl -L -o yolov4-tiny.cfg https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg
curl -L -o yolov4-tiny.weights https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/yolov4-tiny.weights

echo "[3/3] Downloading Vosk offline small English speech model..."
curl -L -o vosk-model-small-en-us-0.15.zip https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip
unzip -q -o vosk-model-small-en-us-0.15.zip
rm -rf vosk-model
mv vosk-model-small-en-us-0.15 vosk-model
rm -f vosk-model-small-en-us-0.15.zip

echo "All models downloaded into ./models/"
