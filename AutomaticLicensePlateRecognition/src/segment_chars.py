import cv2
import numpy as np
import os
from typing import List, Tuple

from prepare_plate import prepare_plate


def segment_characters(binary_plate: np.ndarray, debug: bool = False) -> Tuple[List[np.ndarray], np.ndarray]:


    plate_h, plate_w = binary_plate.shape[:2]
    annotated = cv2.cvtColor(binary_plate, cv2.COLOR_GRAY2BGR)


    kernel = np.ones((3, 1), np.uint8)  # vertical kernel
    binary_plate_sep = cv2.erode(binary_plate, kernel, iterations=1)

    contours, _ = cv2.findContours(
        binary_plate_sep.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )


    contours, _ = cv2.findContours(binary_plate.copy(),
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    char_candidates = []

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)


        if h < 0.3 * plate_h:
            continue

        if h > 1.1 * plate_h:
            continue

        if w < 0.02 * plate_w:
            continue

        if w > 0.6 * plate_w:
            continue

        char_candidates.append((x, y, w, h))

    if not char_candidates:
        print("[WARN] Nu s-au găsit contururi valide pentru caractere.")
        return [], annotated


    char_candidates = sorted(char_candidates, key=lambda b: b[0])

    char_images: List[np.ndarray] = []

    for (x, y, w, h) in char_candidates:

        char_img = binary_plate[y:y + h, x:x + w]


        pad = 2
        char_img = cv2.copyMakeBorder(char_img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)

        char_images.append(char_img)


        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), 1)

    if debug:
        cv2.imshow("Binary plate", binary_plate)
        cv2.imshow("Annotated characters", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    print(f"[INFO] S-au segmentat {len(char_images)} caractere.")
    return char_images, annotated


if __name__ == "__main__":
    plate = cv2.imread("../data/plates/test_plate.jpg")
    if plate is None:
        print("[ERROR] Nu pot citi ../data/plates/test_plate.jpg")
        exit(1)

    binary_plate = prepare_plate(plate, debug=False)

    chars, annotated = segment_characters(binary_plate, debug=True)

    os.makedirs("../data/plates/segments", exist_ok=True)

    for i, ch in enumerate(chars):
        out_path = f"../data/plates/segments/char_{i+1}.png"
        cv2.imwrite(out_path, ch)

    cv2.imwrite("../data/plates/test_plate_annotated_chars.jpg", annotated)

    print("[INFO] Caracterele au fost salvate în data/plates/segments/")
