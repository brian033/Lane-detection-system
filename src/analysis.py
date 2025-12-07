import config

def calculate_lane_center(left_line, right_line, height):
    """
    Calculates the x-coordinate of the lane center at a specific height (usually bottom of frame).
    """
    if left_line is None or right_line is None:
        return None

    # Extract bottom x coordinates (x1, y1) where y1 is the bottom
    # Note: In make_coordinates, (x1, y1) corresponds to y=height
    l_x1, l_y1, _, _ = left_line
    r_x1, r_y1, _, _ = right_line

    # Ensure we are using the points at the bottom of the image
    # We assume make_coordinates returns (x1, y1) as the bottom point

    lane_center_x = (l_x1 + r_x1) / 2
    return lane_center_x

def calculate_deviation(lane_center_x, image_width):
    """
    Calculates the deviation of the vehicle from the lane center.
    Positive = Vehicle is to the RIGHT of center (Lane center is to the LEFT)
    Negative = Vehicle is to the LEFT of center (Lane center is to the RIGHT)

    Wait, let's define it from the perspective of the vehicle's position relative to the lane.
    Vehicle Center is fixed at image_width / 2.

    Deviation = Vehicle Center - Lane Center

    If Vehicle Center (640) > Lane Center (600) -> Result +40.
    Means Vehicle is to the RIGHT of the lane center.

    If Vehicle Center (640) < Lane Center (700) -> Result -60.
    Means Vehicle is to the LEFT of the lane center.
    """
    if lane_center_x is None:
        return None

    vehicle_center_x = image_width / 2
    deviation = vehicle_center_x - lane_center_x
    return deviation
