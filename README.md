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

## How to run it — step by step (no coding experience needed)

You don't need to know how to code to try this out. Just follow these steps
in order.

**1. Install Python**
If you don't already have Python on your computer, download it from
[python.org/downloads](https://www.python.org/downloads/) and install it.
On Windows, make sure to tick the box that says **"Add Python to PATH"**
during installation.

**2. Download this project**
On this GitHub page, click the green **Code** button near the top, then
click **Download ZIP**. Once downloaded, unzip the folder anywhere on your
computer (e.g., your Desktop).

**3. Open a terminal in that folder**
- **Windows:** open the unzipped folder, click into the address bar at the
  top of the folder window, type `cmd`, and press Enter.
- **Mac:** right-click the folder → "New Terminal at Folder" (or open
  Terminal and type `cd ` followed by dragging the folder into the window,
  then press Enter).

**4. Install the required tools**
In the terminal window that opened, type this and press Enter:
```
pip install -r requirements.txt
```
Wait for it to finish (this only needs to be done once).

**5. Run the project**
Type this and press Enter:
```
python image_processing_toolkit.py sample_input.jpg
```

**6. See the results**
After it finishes, look inside the same folder — you'll see four new image
files (`output_1_grayscale.jpg`, `output_2_threshold.jpg`,
`output_3_edges.jpg`, `output_4_contours_counted.jpg`). Open any of them
with your regular photo viewer to see each step of the pipeline.

**Want to try your own image?** Put any `.jpg` image file into the same
folder, then repeat step 5 but replace `sample_input.jpg` with your image's
file name.

## Stack

Python, OpenCV, NumPy

## What's changed recently

- Added `requirements.txt` so dependencies install in one command instead
  of guessing them from the README
- Added an MIT license
- Rewrote these run instructions so someone with no coding background can
  follow them end to end

## Next step

This is the foundation for a larger real-time object detection project
(YOLO + PyTorch) — currently being studied theoretically, to be built out
next.
