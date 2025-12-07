import cv2
import numpy as np
import matplotlib.pyplot as plt
import config

def draw_overlay(frame, left_line, right_line, lane_center_x, deviation):
    """
    Draws lane lines, center line, and info text on the frame.
    """
    # Create a copy to draw on
    overlay_frame = frame.copy()
    height, width = frame.shape[:2]

    # Draw Lane Lines (Green)
    if left_line is not None:
        cv2.line(overlay_frame, (left_line[0], left_line[1]), (left_line[2], left_line[3]), (0, 255, 0), 10)
    if right_line is not None:
        cv2.line(overlay_frame, (right_line[0], right_line[1]), (right_line[2], right_line[3]), (0, 255, 0), 10)

    # Draw Lane Center (Blue)
    if lane_center_x is not None:
        # Draw a short vertical line at the bottom to indicate center
        cv2.line(overlay_frame, (int(lane_center_x), height), (int(lane_center_x), height - 50), (255, 0, 0), 5)

    # Draw Vehicle Center (Red)
    vehicle_center_x = int(width / 2)
    cv2.line(overlay_frame, (vehicle_center_x, height), (vehicle_center_x, height - 50), (0, 0, 255), 5)

    # Draw Text
    font = cv2.FONT_HERSHEY_SIMPLEX
    if deviation is not None:
        text = f"Deviation: {deviation:.2f} px"
        color = (0, 255, 255) # Yellow
    else:
        text = "Deviation: N/A"
        color = (0, 0, 255) # Red

    cv2.putText(overlay_frame, text, (50, 50), font, 1, color, 2, cv2.LINE_AA)

    # Blend with original to make lines semi-transparent if desired (optional, here we just return drawn)
    return overlay_frame

def plot_deviation(deviation_history, fps, save_path):
    """
    Generates and saves the deviation plot.
    """
    plt.figure(figsize=(10, 6))

    # Create time axis
    time_axis = [i / fps for i in range(len(deviation_history))]

    # Filter out None values for plotting (or replace with 0 or interpolate)
    # For simplicity, we just skip Nones or set to 0
    clean_data = [d if d is not None else 0 for d in deviation_history]

    plt.plot(time_axis, clean_data, label='Lateral Deviation')
    plt.axhline(y=0, color='r', linestyle='--', label='Center')

    plt.title('Vehicle Lateral Deviation Over Time')
    plt.xlabel('Time (seconds)')
    plt.ylabel('Deviation (pixels)')
    plt.legend()
    plt.grid(True)

    plt.savefig(save_path)
    plt.close()
