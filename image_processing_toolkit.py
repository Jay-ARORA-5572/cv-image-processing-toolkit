"""
Image Processing & Classification Mini-Project
------------------------------------------------
A small OpenCV toolkit covering core image-processing operations:
grayscale conversion, thresholding, edge detection, and contour detection
with basic shape/object counting.

Usage:
    python image_processing_toolkit.py <input_image_path>
"""

import sys
import cv2
import numpy as np


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {path}")
    return img


def to_grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def apply_threshold(gray_img, thresh_val=127):
    _, thresh = cv2.threshold(gray_img, thresh_val, 255, cv2.THRESH_BINARY)
    return thresh


def detect_edges(gray_img, low=50, high=150):
    blurred = cv2.GaussianBlur(gray_img, (5, 5), 0)
    edges = cv2.Canny(blurred, low, high)
    return edges


def find_and_count_contours(edges_img, original_img):
    # Dilate edges slightly so shape outlines form closed contours
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(edges_img, kernel, iterations=2)

    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    output = original_img.copy()
    count = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 800:  # filter out noise
            count += 1
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(output, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(
                output, f"#{count}", (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
            )
    return output, count


def run_pipeline(input_path):
    img = load_image(input_path)

    gray = to_grayscale(img)
    cv2.imwrite("output_1_grayscale.jpg", gray)

    thresh = apply_threshold(gray)
    cv2.imwrite("output_2_threshold.jpg", thresh)

    edges = detect_edges(gray)
    cv2.imwrite("output_3_edges.jpg", edges)

    annotated, object_count = find_and_count_contours(edges, img)
    cv2.imwrite("output_4_contours_counted.jpg", annotated)

    print(f"Pipeline complete. Detected objects: {object_count}")
    print("Saved: output_1_grayscale.jpg, output_2_threshold.jpg, "
          "output_3_edges.jpg, output_4_contours_counted.jpg")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "sample_input.jpg"
    run_pipeline(path)
