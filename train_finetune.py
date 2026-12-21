# from pathlib import Path
# from ultralytics import YOLO

# DATA_YAML = Path(
#     r"C:\Users\Olivares\Downloads\philippine_traffic_sign_image_prototype\merged_5class\data.yaml"
# )
# WEIGHTS = Path(
#     r"C:\Users\Olivares\Downloads\philippine_traffic_sign_image_prototype\philippine_traffic_sign_image_prototype\models\traffic_sign_v2_balanced_best.pt"
# )


# def main():
#     model = YOLO(str(WEIGHTS))

#     model.train(
#         data=str(DATA_YAML),
#         epochs=50,
#         patience=15,
#         imgsz=416,  # Helps preserve small/distant OV2640 signs vs. 320
#         batch=16,  # Lower to 8 if you hit RAM/VRAM pressure on CPU/GPU
#         lr0=0.0025,  # Gentle warm-start LR (0.002-0.003 range)
#         lrf=0.01,
#         fliplr=0.0,  # Never flip directional signs
#         flipud=0.0,
#         mosaic=1.0,
#         close_mosaic=10,  # Emphasize full un-cropped signs in final 10 epochs
#         hsv_h=0.015,  # Conservative hue jitter to protect red-bordered signs
#         hsv_s=0.5,
#         hsv_v=0.4,
#         scale=0.5,  # Multi-scale jitter to help bridge close vs. far signs
#         project=r"C:\Users\Olivares\Downloads\philippine_traffic_sign_image_prototype\runs_finetune",
#         name="yolov8n_merged_5class_optB",
#         exist_ok=True,
#     )


# if __name__ == "__main__":
#     main()
from pathlib import Path
from ultralytics import YOLO

DATA_YAML = Path(
    r"C:\Users\Olivares\Downloads\philippine_traffic_sign_image_prototype\merged_5class\data.yaml"
)
WEIGHTS = Path(
    r"C:\Users\Olivares\Downloads\philippine_traffic_sign_image_prototype\philippine_traffic_sign_image_prototype\models\traffic_sign_v2_balanced_best.pt"
)


def main():
    model = YOLO(str(WEIGHTS))

    model.train(
        data=str(DATA_YAML),
        epochs=45,
        patience=15,
        imgsz=416,
        batch=16,
        workers=0,  # Fixes Windows WinError 1114 (shm.dll) on worker respawn
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        fliplr=0.0,  # Disable horizontal flip for directional signs
        flipud=0.0,
        degrees=5.0,  # Reduced from 10.0 to protect tight box IoU (or 0.0 to match optB)
        mosaic=1.0,
        close_mosaic=15,  # Turns mosaic OFF entering epoch 31
        erasing=0.1,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        scale=0.5,
        seed=0,
        deterministic=True,
        project=r"C:\Users\Olivares\Downloads\philippine_traffic_sign_image_prototype\runs_finetune",
        name="yolov8n_merged_5class_v2_adamw_w0",  # Fresh folder -> keeps optB & crashed run intact
        exist_ok=False,
    )


if __name__ == "__main__":
    main()
