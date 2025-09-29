import cv2
import numpy as np
import pytesseract
from PIL import Image
import os
import glob

# Configure pytesseract path (uncomment if needed)
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'  # Windows
# pytesseract.pytesseract.tesseract_cmd = r'/usr/bin/tesseract'  # Linux/Mac

def license_plate_recognition(image_path):
    """
    Recognize license plate from car image.
    Args:
        image_path: Path to the image file
    Returns:
        Extracted license plate text
    """
    if not os.path.isfile(image_path):
        return "Error: Image file not found"

    img = cv2.imread(image_path)
    if img is None:
        return "Error: Could not read image file"

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    edged = cv2.Canny(gray, 30, 200)

    cnts, _ = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:10]

    screenCnt = None
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.018 * peri, True)
        if len(approx) == 4:
            screenCnt = approx
            break

    if screenCnt is None:
        # fallback to rectangular detection
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 11, 2)
        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        possible_plates = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            aspect_ratio = w / float(h)
            if 2.0 < aspect_ratio < 5.5 and w > 100 and h > 30:
                possible_plates.append((x, y, w, h))
        if possible_plates:
            possible_plates.sort(key=lambda x: x[2], reverse=True)
            x, y, w, h = possible_plates[0]
            plate_img = gray[y:y + h, x:x + w]
        else:
            plate_img = gray
    else:
        mask = np.zeros(gray.shape, np.uint8)
        cv2.drawContours(mask, [screenCnt], 0, 255, -1)
        x, y, w, h = cv2.boundingRect(screenCnt)
        plate_img = gray[y:y + h, x:x + w]

    # Preprocess for OCR
    plate_img = cv2.resize(plate_img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    plate_img = cv2.adaptiveThreshold(plate_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 11, 2)
    kernel = np.ones((1, 1), np.uint8)
    plate_img = cv2.morphologyEx(plate_img, cv2.MORPH_OPEN, kernel)
    plate_img = cv2.morphologyEx(plate_img, cv2.MORPH_CLOSE, kernel)

    # OCR
    configs = [
        r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -l eng',
        r'--oem 3 --psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -l eng',
        r'--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -l eng'
    ]

    text = ""
    for config in configs:
        text = pytesseract.image_to_string(plate_img, config=config)
        text = ''.join(e for e in text if e.isalnum())
        if len(text) >= 4:
            break

    return text if text else "No license plate detected"


def process_image_with_visualization(image_path, output_path=None):
    """
    Process an image and save the visualization showing detected license plate.
    """
    if not os.path.isfile(image_path):
        return "Error: Image file not found", None

    img = cv2.imread(image_path)
    if img is None:
        return "Error: Could not read image file", None

    text = license_plate_recognition(image_path)

    result_img = img.copy()
    cv2.putText(result_img, text, (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)

    if output_path:
        cv2.imwrite(output_path, result_img)

    return text, output_path


def main():
    # Process multiple images in a folder
    image_dir = 'car_images'
    if os.path.isdir(image_dir):
        image_files = glob.glob(os.path.join(image_dir, '*.jpg')) + \
                      glob.glob(os.path.join(image_dir, '*.jpeg')) + \
                      glob.glob(os.path.join(image_dir, '*.png'))

        if not os.path.exists('output'):
            os.makedirs('output')

        for img_path in image_files:
            print(f"Processing {img_path}...")
            file_name = os.path.basename(img_path)
            output_path = os.path.join('output', f'processed_{file_name}')
            text, _ = process_image_with_visualization(img_path, output_path)
            print(f"License plate: {text}")
            print(f"Output saved to {output_path}")
            print('-' * 50)

    # Process single image
    image_path = input("Enter the path to the car image: ")
    if os.path.isfile(image_path):
        text = license_plate_recognition(image_path)
        print(f"License plate: {text}")
        visualize = input("Do you want to visualize the detection? (y/n): ").lower() == 'y'
        if visualize:
            if not os.path.exists('output'):
                os.makedirs('output')
            output_path = os.path.join('output', f'processed_{os.path.basename(image_path)}')
            text, out_path = process_image_with_visualization(image_path, output_path)
            print(f"Output saved to {out_path}")
    else:
        print("File not found.")


if __name__ == "__main__":
    main()
