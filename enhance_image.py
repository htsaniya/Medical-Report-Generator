# enhancement/enhance_image.py
import os
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm

def estimate_gamma(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray) / 255.0
    if brightness < 0.4:
        return 1.5
    elif brightness > 0.7:
        return 0.8
    else:
        return 1.0

def adaptive_gamma_correction(image):
    gamma = estimate_gamma(image)
    invGamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** invGamma * 255 for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def apply_clahe(image):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

def enhance_and_save(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    image_paths = glob(os.path.join(input_folder, '*.png'))

    for path in tqdm(image_paths, desc="Enhancing images"):
        img = cv2.imread(path)
        if img is None:
            continue
        agc_img = adaptive_gamma_correction(img)
        clahe_img = apply_clahe(agc_img)
        filename = os.path.basename(path)
        cv2.imwrite(os.path.join(output_folder, filename), clahe_img)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='data/raw', help='Folder with raw PNG images')
    parser.add_argument('--output', default='data/enhanced', help='Folder to save enhanced PNG images')
    args = parser.parse_args()

    enhance_and_save(args.input, args.output)
