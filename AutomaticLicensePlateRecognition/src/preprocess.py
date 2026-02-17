import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

def preprocess_image(image_path: str, show: bool = False):

    img = cv2.imread(image_path)

    if img is None:
        print(f"[ERROR] Nu pot citi imaginea: {image_path}")
        return


    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


    gray_denoised = cv2.bilateralFilter(gray, 11, 17, 17)


    equalized = cv2.equalizeHist(gray_denoised)


    if show:
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 3, 1); plt.title("Original"); plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); plt.axis("off")
        plt.subplot(1, 3, 2); plt.title("Gray"); plt.imshow(gray, cmap="gray"); plt.axis("off")
        plt.subplot(1, 3, 3); plt.title("Equalized"); plt.imshow(equalized, cmap="gray"); plt.axis("off")
        plt.tight_layout()
        plt.show()


    os.makedirs("../data/results", exist_ok=True)
    base = os.path.basename(image_path)
    out_path = os.path.join("../data/results", f"preprocessed_{base}")
    cv2.imwrite(out_path, equalized)

    print(f"[INFO] Saved preprocessed image to {out_path}")


if __name__ == "__main__":

    folder = "../data/raw"
    for filename in os.listdir(folder):
        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            preprocess_image(os.path.join(folder, filename), show=False)
