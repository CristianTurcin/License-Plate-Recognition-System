
import cv2
import numpy as np
import easyocr
from typing import List, Tuple

WHITELIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_EASY_READER = easyocr.Reader(['en'], gpu=False)


def _clean_alnum(text: str) -> str:
    if not text:
        return ""
    text = text.upper()
    return "".join([c for c in text if c.isalnum()])


def _max_run_len(s: str) -> int:
    if not s:
        return 0
    best = 1
    run = 1
    for i in range(1, len(s)):
        if s[i] == s[i - 1]:
            run += 1
            best = max(best, run)
        else:
            run = 1
    return best


def _score_plate(text: str, conf01: float) -> float:
    text = _clean_alnum(text)
    if not text:
        return -1e9


    if text.startswith("RO") and len(text) >= 6:
        text = text[2:]

    L = len(text)
    if 6 <= L <= 7:
        len_score = 12.0
    elif 5 <= L <= 9:
        len_score = 6.0
    else:
        len_score = -6.0

    run = _max_run_len(text)
    rep_pen = -10.0 if run >= 4 else (-4.0 if run == 3 else 0.0)

    return len_score + rep_pen + float(conf01) * 10.0


def _prep_variants_for_easy(plate_roi: np.ndarray) -> List[np.ndarray]:

    if len(plate_roi.shape) == 3:
        gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = plate_roi.copy()


    gray = cv2.resize(gray, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)


    gray = cv2.bilateralFilter(gray, 7, 50, 50)


    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g1 = clahe.apply(gray)


    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]], dtype=np.float32)
    g2 = cv2.filter2D(g1, -1, kernel)

    variants = [g1, g2, 255 - g1, 255 - g2]


    h, w = g1.shape[:2]
    cut = int(0.14 * w)
    if cut > 0 and w - cut > 50:
        for img in (g1, g2, 255 - g1, 255 - g2):
            variants.append(img[:, cut:])

    return variants


def _read_easy(img: np.ndarray, aggressive: bool = False):

    if not aggressive:
        return _EASY_READER.readtext(
            img,
            detail=1,
            allowlist=WHITELIST,
            paragraph=False
        )
    else:
        return _EASY_READER.readtext(
            img,
            detail=1,
            allowlist=WHITELIST,
            paragraph=False,
            text_threshold=0.4,
            low_text=0.3,
            link_threshold=0.4,
            canvas_size=2560,
            mag_ratio=2.0,
            add_margin=0.05
        )


def _bbox_min_x(bbox) -> float:

    xs = [p[0] for p in bbox]
    return float(min(xs))


def _post_fix_ro(text: str) -> str:
    text = _clean_alnum(text)
    if text.startswith("RO") and len(text) >= 6:
        return text[2:]
    return text


def ocr_plate_whole(plate_roi: np.ndarray, debug: bool = False) -> Tuple[str, float]:
    best_text = ""
    best_score = -1e9

    for img in _prep_variants_for_easy(plate_roi):
        for aggressive in (False, True):
            results = _read_easy(img, aggressive=aggressive)
            if not results:
                continue


            results_sorted = sorted(results, key=lambda r: _bbox_min_x(r[0]))

            parts = []
            confs = []

            for (bbox, text, conf) in results_sorted:
                t = _clean_alnum(text)
                if not t:
                    continue

                if t == "RO":
                    continue
                parts.append(t)
                confs.append(float(conf))

            joined = _post_fix_ro("".join(parts))
            avg_conf = float(np.mean(confs)) if confs else 0.0
            sc = _score_plate(joined, avg_conf)

            if sc > best_score:
                best_score = sc
                best_text = joined

    if debug:
        print(f"[DEBUG] EasyOCR best='{best_text}', score={best_score:.2f}")

    return best_text, best_score


def is_plate_text_plausible(text: str) -> bool:

    text = _clean_alnum(text)
    if not text:
        return False
    if any(c not in WHITELIST for c in text):
        return False
    return 5 <= len(text) <= 9



def ocr_single_char(char_img: np.ndarray, debug: bool = False) -> str:
    """
    Dacă NU mai faci segmentare, nu ai nevoie de asta.
    O las ca placeholder ca să nu-ți pice importurile vechi.
    """
    return ""


def ocr_from_char_images(char_images: List[np.ndarray]) -> str:
    """
    Placeholder (pentru compatibilitate). Dacă nu mai segmentezi, nu se folosește.
    """
    return ""


def ocr_from_segments(folder_path: str = "../data/plates/segments") -> str:
    """
    Placeholder (pentru compatibilitate).
    """
    return ""


if __name__ == "__main__":

    print("ocr.py loaded (EasyOCR primary).")
