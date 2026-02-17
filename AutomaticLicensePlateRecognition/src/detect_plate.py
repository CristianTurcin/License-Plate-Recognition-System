import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple

from ultralytics import YOLO

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

MODEL_PATH = "LP-detection.pt"

CONF_TH = 0.30
IOU_TH = 0.45
TOPK = 5


PLATES_DIR = Path(__file__).resolve().parents[1] / "data" / "plates"
PLATES_DIR.mkdir(parents=True, exist_ok=True)


def detect_plate(image_path: str, debug: bool = False) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Nu pot citi imaginea: {image_path}")
        return None, None

    model = YOLO(MODEL_PATH)

    res = model.predict(source=img, conf=CONF_TH, iou=IOU_TH, verbose=False)[0]
    if res.boxes is None or len(res.boxes) == 0:
        print("[WARN] YOLO: nu a detectat nicio plăcuță.")
        return None, img

    boxes = res.boxes.xyxy.cpu().numpy().astype(int)
    confs = res.boxes.conf.cpu().numpy()

    order = np.argsort(-confs)
    boxes = boxes[order]
    confs = confs[order]

    annotated = img.copy()
    stem = Path(image_path).stem

    for i in range(min(TOPK, len(boxes))):
        x1, y1, x2, y2 = boxes[i]


        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(img.shape[1] - 1, x2)
        y2 = min(img.shape[0] - 1, y2)


        roi = img[y1:y2 + 1, x1:x2 + 1]
        if roi is None or roi.size == 0:
            print(f"[WARN] ROI invalid pentru candidatul #{i}")
            continue


        out_path = PLATES_DIR / f"{stem}_plate_{i}.png"
        ok = cv2.imwrite(str(out_path), roi)
        print(f"[DEBUG] Saved plate -> {out_path} | ok={ok} | shape={roi.shape}")


        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            f"plate {confs[i]:.2f}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        if debug:
            cv2.imshow("Detected plate", roi)
            cv2.imshow("Annotated", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return roi, annotated

    print("[WARN] YOLO: candidați existenți, dar niciun ROI valid.")
    return None, img
