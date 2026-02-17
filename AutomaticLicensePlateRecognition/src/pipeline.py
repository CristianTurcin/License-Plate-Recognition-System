import os
import cv2

from detect_plate import detect_plate
from prepare_plate import prepare_plate
from ocr import ocr_plate_whole


DEBUG_SAVE = True


def process_image(image_path: str, output_dir: str = "../data/results") -> None:
    print(f"\n[INFO] Procesez imaginea: {image_path}")


    plate_roi, annotated_detection = detect_plate(image_path, debug=False)
    if plate_roi is None:
        print("[WARN] Nu am detectat plăcuța.")
        return

    base_name = os.path.basename(image_path)


    binary_plate = prepare_plate(plate_roi, debug=False)

    if DEBUG_SAVE:
        os.makedirs("../data/debug/plate_roi", exist_ok=True)
        cv2.imwrite(os.path.join("../data/debug/plate_roi", f"roi_{base_name}"), plate_roi)

        os.makedirs("../data/debug/binary", exist_ok=True)
        cv2.imwrite(os.path.join("../data/debug/binary", f"binary_{base_name}"), binary_plate)


    plate_text, score = ocr_plate_whole(plate_roi, debug=False)


    result_img = annotated_detection.copy()
    cv2.putText(
        result_img,
        plate_text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2,
        cv2.LINE_AA
    )


    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"final_{base_name}")
    cv2.imwrite(out_path, result_img)

    print(f"[RESULT] {base_name}: '{plate_text}' (EasyOCR score={score:.2f}) (salvat în {out_path})")


if __name__ == "__main__":
    input_folder = "../data/raw"

    for f in os.listdir(input_folder):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            process_image(os.path.join(input_folder, f))
