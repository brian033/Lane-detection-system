# Final Project Specification: Lane Detection & Lateral Deviation Estimation

## 1. Project Overview
This project aims to develop a robust, classical image-processing system to detect road lane boundaries from dashcam video and estimate the vehicle's lateral deviation from the lane center. The system will generate a visual overlay on the video and a quantitative time-series plot of the vehicle's stability.

**Goal:** Implement a complete pipeline using Python and OpenCV to analyze road video, detect lanes without deep learning, and provide actionable metrics (lateral deviation).

## 2. Development Framework & Environment

### 2.1 Technology Stack
*   **Language:** Python 3.8+
*   **Core Library:** OpenCV (`cv2`) - **All functions permitted** (as per project rules).
*   **Numerical Processing:** NumPy (`numpy`) - For matrix operations and masking.
*   **Visualization:** Matplotlib (`matplotlib.pyplot`) - For generating the deviation time-series plot.
*   **Video Handling:** OpenCV `VideoWriter` - For saving the processed output.
*   **Optional API:** FastAPI or Flask - For serving the analysis backend.

### 2.2 Recommended Directory Structure
```text
project_root/
├── main.py                 # Entry point of the application
├── config.py               # Configuration parameters (thresholds, ROI, etc.)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py    # Grayscale, Blur, ROI selection
│   ├── detectors/          # Modular detection algorithms
│   │   ├── __init__.py
│   │   ├── base.py         # Abstract Base Class for detectors
│   │   └── hough.py        # Standard Hough Transform implementation
│   ├── analysis.py         # Lane center calculation, Deviation logic
│   └── visualization.py    # Drawing lines, text, and plots
├── assets/
│   └── input_video.mp4     # Test video
├── output/
│   ├── processed_video.mp4 # Result video
│   └── deviation_plot.png  # Result plot
└── requirements.txt        # Dependencies
```

## 3. Input / Output Specification

### 3.1 Input
*   **Source:** Dashcam video file (Format: `.mp4`, `.avi`, or `.mov`).
*   **Resolution:** Supports standard resolutions (e.g., 1280x720, 1920x1080).
*   **Configuration:** Adjustable parameters for:
    *   Canny Edge Detection thresholds (low/high).
    *   Hough Transform parameters (rho, theta, threshold, min_line_length, max_line_gap).
    *   ROI (Region of Interest) vertices (trapezoidal shape).

### 3.2 Output
1.  **Processed Video (`output.mp4`)**:
    *   Original video frames with overlay.
    *   **Visual Elements:**
        *   **Green Lines:** Detected left and right lane boundaries.
        *   **Blue Line:** Computed lane center.
        *   **Red Dot/Line:** Image center (Vehicle center).
        *   **Text Info:** Real-time "Lateral Deviation: X px".
2.  **Deviation Analysis Plot (`plot.png`)**:
    *   **X-Axis:** Time (seconds) or Frame Number.
    *   **Y-Axis:** Lateral Deviation (pixels).
    *   **Content:** A continuous line graph showing the vehicle's drift over the duration of the video.
3.  **Console Output**:
    *   Progress bar or frame counter.
    *   Average processing time per frame (FPS).

## 4. Expected Layout & Visualization

### 4.1 Video Frame Overlay (ASCII Art)
The processed video frame will visually indicate the lanes and the deviation.

```text
+--------------------------------------------------+
|  [Frame: 1245]  [FPS: 28.5]                      | <--- Status Info
|  [Deviation: -15 px (Left)]                      | <--- Real-time Metric
|                                                  |
|                                                  |
|                      (Sky/Background)            |
|                                                  |
|           /                           \          |
|          /                             \         |
|         /             |                 \        |
|        /              |                  \       |
|       /   (Left)      | (Center)  (Right) \      |
|      /    Lane        |  Line      Lane    \     |
|     /     ======      |           ======    \    |
|    /                  |                      \   |
|   /                   |                       \  |
|  /                    X (Vehicle Center)       \ |
| /                     |                         \|
+--------------------------------------------------+
 Legend:
 / \ : Detected Lane Boundaries (Green)
  |  : Computed Lane Center (Blue)
  X  : Fixed Vehicle Center (Red) - usually image center
```

### 4.2 Deviation Plot Layout
A static image generated at the end of processing.

```text
+--------------------------------------------------+
|           Vehicle Lateral Deviation              |
|                                                  |
| +40 |                    /\                      |
|     |                   /  \                     |
| P   |                  /    \                    |
| i 0 |-----------------/------\------------------ | <--- Center (Ideal)
| x   |      \         /        \        /         |
| e   |       \       /          \______/          |
| l -40|        \_____/                            |
| s   |                                            |
|     +--------------------------------------------+
|      0       10      20      30      40      50  |
|                   Time (seconds)                 |
+--------------------------------------------------+
```

## 5. Detailed Functional Modules

### 5.1 Preprocessing (`src/preprocessing.py`)
*   **`grayscale(image)`**: Convert RGB to Grayscale.
*   **`gaussian_blur(image, kernel_size)`**: Reduce noise to improve edge detection.
*   **`region_of_interest(image)`**: Apply a mask to keep only the road area (usually a trapezoid at the bottom).

### 5.2 Detection Core (`src/detection.py`)
*   **`detect_edges(image)`**: Apply Canny Edge Detection.
*   **`hough_lines(image)`**: Use `cv2.HoughLinesP` to find line segments.
*   **`average_slope_intercept(lines)`**:
    *   Filter lines by slope (remove horizontal/vertical noise).
    *   Separate into Left (negative slope) and Right (positive slope) groups.
    *   Average the lines to produce one single strong line for each side.

### 5.3 Analysis (`src/analysis.py`)
*   **`calculate_lane_center(left_line, right_line, height)`**:
    *   Compute x-coordinates of both lines at a specific y-coordinate (e.g., bottom of frame).
    *   `lane_center_x = (left_x + right_x) / 2`
*   **`calculate_deviation(lane_center_x, image_width)`**:
    *   `vehicle_center_x = image_width / 2` (assuming camera is centered).
    *   `deviation = vehicle_center_x - lane_center_x`

### 5.4 Visualization (`src/visualization.py`)
*   **`draw_lines(image, lines)`**: Overlay detected lines on the original frame.
*   **`display_info(image, deviation)`**: Put text on the frame using `cv2.putText`.
*   **`plot_deviation(deviation_history)`**: Generate the Matplotlib graph.

## 6. Implementation Steps
1.  **Setup**: Create project structure and install `opencv-python`, `matplotlib`.
2.  **Stage 1 - Basic Detection**: Implement Canny + Hough to see raw lines on video.
3.  **Stage 2 - Refinement**: Implement slope filtering and line averaging to get stable single lines for left/right.
4.  **Stage 3 - Metrics**: Calculate center point and deviation value per frame.
5.  **Stage 4 - Visualization**: Add text overlay and generate the final plot.
6.  **Stage 5 - Tuning**: Adjust thresholds for the specific test video conditions.

## 9. Complexity Note: Curved Roads
*   **Current Approach (Straight Lines):** Uses `HoughLinesP`. This is robust for straight highways and gentle curves where the lane looks linear in the ROI. **Complexity: Low/Medium.**
*   **Curved Road Handling:** To properly handle sharp curves, we would need:
    1.  **Perspective Transform:** Warp image to "Bird's Eye View".
    2.  **Sliding Window / Histogram:** To find lane pixels.
    3.  **Polynomial Fitting:** Fit a 2nd-degree polynomial ($Ax^2 + Bx + C$).
    *   **Verdict:** This significantly increases complexity. We will stick to the **Straight Line** approach as the primary objective.
    *   **Design Requirement:** The code must be **Modular**. The `LaneDetector` should be an abstract class or interface, allowing us to swap `HoughLaneDetector` with `CurvedLaneDetector` (Perspective + Polyfit) in the future without rewriting the main loop.
