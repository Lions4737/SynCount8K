# Counting Evaluation

CountGD, threshold-sweep, and YOLOv11 evaluation code is coming soon.

## Exploratory YOLOv8 Analysis

Run from the repository root in a separate environment with a local YOLOv8x checkpoint:

```bash
python -m pip install -r evaluation/counting/requirements-legacy-yolov8.txt

YOLO_IMAGE_ROOT=outputs/generated YOLO_RUN_LABEL=sdxl \
YOLO_MODEL=checkpoints/yolov8x.pt YOLO_RESULTS_DIR=outputs/counting/yolov8 \
  python evaluation/counting/legacy_yolov8_counting.py
```

Arrange input images in count-word/category folders. Results and plots are written to `YOLO_RESULTS_DIR`.

This exploratory script uses a different protocol from the paper's CountGD/YOLOv11 evaluation.
