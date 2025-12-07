import cv2
import numpy as np
import config
from src.preprocessing import grayscale, gaussian_blur, region_of_interest
from src.detectors.base import LaneDetector

class HoughLaneDetector(LaneDetector):
    def detect(self, frame, params=None):
        if params is None:
            params = config

        # 1. Preprocessing
        gray = grayscale(frame)
        blur = gaussian_blur(gray, params.BLUR_KERNEL_SIZE)
        edges = cv2.Canny(blur, params.CANNY_LOW_THRESHOLD, params.CANNY_HIGH_THRESHOLD)
        masked_edges = region_of_interest(edges)

        # 2. Hough Transform
        lines = cv2.HoughLinesP(
            masked_edges,
            params.HOUGH_RHO,
            params.HOUGH_THETA,
            params.HOUGH_THRESHOLD,
            np.array([]),
            minLineLength=params.HOUGH_MIN_LINE_LENGTH,
            maxLineGap=params.HOUGH_MAX_LINE_GAP
        )

        # 3. Average Lines
        left_line, right_line = self._average_slope_intercept(frame, lines, params)

        intermediates = {
            "edges": edges,
            "masked_edges": masked_edges
        }

        return left_line, right_line, intermediates

    def _average_slope_intercept(self, image, lines, params):
        """
        Takes in a set of lines and averages them into a single left and right line.
        """
        left_fit = []
        right_fit = []

        if lines is None:
            return None, None

        height, width = image.shape[:2]
        boundary = 1/3
        left_region_boundary = width * (1 - boundary)
        right_region_boundary = width * boundary

        for line in lines:
            for x1, y1, x2, y2 in line:
                if x1 == x2:
                    continue # Ignore vertical lines

                parameters = np.polyfit((x1, x2), (y1, y2), 1)
                slope = parameters[0]
                intercept = parameters[1]

                # Check slope to filter out horizontal-ish lines
                if abs(slope) < params.SLOPE_THRESHOLD_MIN or abs(slope) > params.SLOPE_THRESHOLD_MAX:
                    continue

                if slope < 0:
                    # Left lane (negative slope in image coordinates)
                    # Optional: Check if it's on the left side of the image
                    if x1 < left_region_boundary and x2 < left_region_boundary:
                        left_fit.append((slope, intercept))
                else:
                    # Right lane (positive slope)
                    # Optional: Check if it's on the right side of the image
                    if x1 > right_region_boundary and x2 > right_region_boundary:
                        right_fit.append((slope, intercept))

        left_fit_average = np.average(left_fit, axis=0)
        right_fit_average = np.average(right_fit, axis=0)

        left_line = self._make_coordinates(image, left_fit_average, params)
        right_line = self._make_coordinates(image, right_fit_average, params)

        return left_line, right_line

    def _make_coordinates(self, image, line_parameters, params):
        if line_parameters is None or np.isnan(line_parameters).any():
            return None

        slope, intercept = line_parameters
        y1 = image.shape[0]
        y2 = int(y1 * (1 - params.ROI_HEIGHT_PCT)) # Match ROI height

        # x = (y - b) / m
        try:
            x1 = int((y1 - intercept) / slope)
            x2 = int((y2 - intercept) / slope)
            return (x1, y1, x2, y2)
        except OverflowError:
            return None
