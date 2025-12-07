import numpy as np

# Video Config
RESIZE_WIDTH = 1280
RESIZE_HEIGHT = 720

# Canny Edge Detection
CANNY_LOW_THRESHOLD = 50
CANNY_HIGH_THRESHOLD = 150

# Gaussian Blur
BLUR_KERNEL_SIZE = (5, 5)

# ROI Config (Trapezoid percentages)
ROI_TOP_WIDTH_PCT = 0.45
ROI_BOTTOM_WIDTH_PCT = 0.90
ROI_HEIGHT_PCT = 0.40  # From bottom
ROI_VERTICAL_SHIFT_PCT = 0.1 # Shift down from center

# Hough Transform
HOUGH_RHO = 1
HOUGH_THETA = np.pi / 180
HOUGH_THRESHOLD = 50
HOUGH_MIN_LINE_LENGTH = 50
HOUGH_MAX_LINE_GAP = 100

# Lane Averaging
SLOPE_THRESHOLD_MIN = 0.4  # Ignore lines that are too horizontal
SLOPE_THRESHOLD_MAX = 2.0  # Ignore lines that are too vertical
