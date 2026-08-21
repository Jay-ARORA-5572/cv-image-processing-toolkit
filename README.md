# Image Processing & Object Counting Toolkit

A small computer vision toolkit built with OpenCV, covering the core
image-processing pipeline used in most CV applications: grayscale
conversion → thresholding → edge detection → contour-based object
detection and counting.

## What it does

Given an input image, the pipeline:

1. Converts it to grayscale
2. Applies binary thresholding
3. Runs Canny edge detection (with Gaussian blur pre-processing)
4. Finds contours from the edge map, filters out noise by area,
   and draws bounding boxes with an object count on each detected shape

## Example

Input:

![input](sample_input.jpg)

Output (detected & counted):

![output](output_4_contours_counted.jpg)

```
Pipeline complete. Detected objects: 3
```

## Why edge-based contours instead of threshold-based

An early version used the binary threshold output directly for contour
detection. That failed on images where a light-colored object sits on a
light background (or a dark object on a dark background) — the shape and
background fall on the same side of the threshold and get merged into one
contour. Switching to Canny edges (with light dilation to close gaps in the
outlines) fixed this, since edge detection responds to local contrast
changes rather than a single global brightness cutoff.

## Run it

```bash
pip install opencv-python numpy
python image_processing_toolkit.py <path_to_image>
```

## Stack

Python, OpenCV, NumPy

## Next step

This is the foundation for a larger real-time object detection project
(YOLO + PyTorch) — currently in progress.
