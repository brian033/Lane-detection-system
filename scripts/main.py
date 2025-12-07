import cv2
import os
import config
from src.detectors.hough import HoughLaneDetector
from src.analysis import calculate_lane_center, calculate_deviation
from src.visualization import draw_overlay, plot_deviation

def main():
    # Paths
    input_video_path = 'assets/input_video.mp4'
    output_video_path = 'output/processed_video.mp4'
    output_plot_path = 'output/deviation_plot.png'

    # Check input
    if not os.path.exists(input_video_path):
        print(f"Error: Input video not found at {input_video_path}")
        return

    # Setup Video Capture
    cap = cv2.VideoCapture(input_video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Setup Video Writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

    # Initialize Detector
    detector = HoughLaneDetector()

    deviation_history = []
    frame_count = 0

    print("Starting processing...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % 100 == 0:
            print(f"Processing frame {frame_count}...")

        # 1. Detect Lines
        left_line, right_line = detector.detect(frame)

        # 2. Analyze
        lane_center = calculate_lane_center(left_line, right_line, height)
        deviation = calculate_deviation(lane_center, width)
        deviation_history.append(deviation)

        # 3. Visualize
        processed_frame = draw_overlay(frame, left_line, right_line, lane_center, deviation)

        # 4. Save
        out.write(processed_frame)

    cap.release()
    out.release()

    print("Video processing complete.")

    # 5. Generate Plot
    print("Generating deviation plot...")
    plot_deviation(deviation_history, fps, output_plot_path)
    print(f"Done! Results saved to {output_video_path} and {output_plot_path}")

if __name__ == "__main__":
    main()
