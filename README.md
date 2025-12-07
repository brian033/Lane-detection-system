# Lane Detection and Lateral Deviation Estimation

A classical image-processing-based system for real-time lane detection and lateral deviation estimation from dashcam video. This project uses OpenCV and Python to detect lane markings and calculate the vehicle's position relative to the lane center, featuring a comprehensive PySide6 GUI for demonstration and analysis.

## Features

*   **Real-time Lane Detection**: Uses Canny Edge Detection and Probabilistic Hough Transform.
*   **Lateral Deviation Estimation**: Calculates the vehicle's drift from the lane center in pixels.
*   **Interactive GUI**:
    *   **Multi-View Display**: See the Final Result, Canny Edges, and ROI Mask simultaneously.
    *   **Real-time Tuning**: Adjust Canny and Hough parameters on the fly.
    *   **Video Scrubbing**: Seek through the video with a progress bar.
    *   **Deviation Plot**: View the full deviation history with a synchronized cursor.
*   **Modular Design**: Easily extensible codebase.

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/yourusername/lane-detection-project.git
    cd lane-detection-project
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  **Run the GUI**:
    ```bash
    python gui.py
    ```

2.  **Load a Video**:
    *   Click "Load Video" and select a dashcam video (e.g., `assets/input_video.mp4`).
    *   The system will pre-calculate the deviation plot and start playing.

3.  **Controls**:
    *   **Sliders**: Adjust thresholds to see how they affect edge and line detection.
    *   **Progress Bar**: Drag to scrub through the video.
    *   **Re-calculate**: If you change parameters, click this to update the deviation plot for the whole video.

## Project Structure

*   `gui.py`: Main entry point for the GUI application.
*   `config.py`: Configuration parameters.
*   `src/`: Core source code.
    *   `preprocessing.py`: Image processing utilities (Grayscale, Blur, ROI).
    *   `detectors/`: Lane detection algorithms (Hough).
    *   `analysis.py`: Deviation calculation logic.
    *   `visualization.py`: Drawing functions.
*   `scripts/`: Helper scripts (e.g., `generate_test_video.py`).
*   `assets/`: Input video files.
*   `report/`: Project report and documentation.
*   `docs/`: Reference documents and specifications.

## Requirements

*   Python 3.x
*   OpenCV (`opencv-python`)
*   NumPy
*   Matplotlib
*   PySide6
