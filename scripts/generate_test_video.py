import cv2
import numpy as np
import os

def create_synthetic_video(filename='assets/input_video.mp4', duration=5, fps=30):
    """
    Creates a synthetic video with moving lane lines to test the detector.
    """
    width, height = 1280, 720
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    # Ensure assets dir exists
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))

    print(f"Generating synthetic video: {filename}...")

    for i in range(duration * fps):
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        # Simulate road (gray)
        cv2.rectangle(frame, (0, height//2), (width, height), (100, 100, 100), -1)

        # Simulate moving lanes (drifting left and right)
        drift = int(50 * np.sin(i / 10))

        # Left Lane (White)
        start_point_l = (200 + drift, height)
        end_point_l = (550 + drift, height // 2 + 100)
        cv2.line(frame, start_point_l, end_point_l, (255, 255, 255), 10)

        # Right Lane (White)
        start_point_r = (1080 + drift, height)
        end_point_r = (730 + drift, height // 2 + 100)
        cv2.line(frame, start_point_r, end_point_r, (255, 255, 255), 10)

        out.write(frame)

    out.release()
    print("Video generation complete.")

if __name__ == "__main__":
    create_synthetic_video()
