import cv2
import numpy as np
import config

def grayscale(image):
    """Applies the Grayscale transform."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

def gaussian_blur(image, kernel_size=config.BLUR_KERNEL_SIZE):
    """Applies a Gaussian Noise kernel."""
    return cv2.GaussianBlur(image, kernel_size, 0)

def region_of_interest(image):
    """
    Applies an image mask.
    Only keeps the region of the image defined by the polygon
    formed from `vertices`. The rest of the image is set to black.
    """
    height, width = image.shape[:2]

    # Define trapezoid vertices based on config
    bottom_left = (int(width * (1 - config.ROI_BOTTOM_WIDTH_PCT) / 2), height)
    bottom_right = (int(width * (1 + config.ROI_BOTTOM_WIDTH_PCT) / 2), height)

    top_y = int(height * (1 - config.ROI_HEIGHT_PCT))
    top_left = (int(width * (1 - config.ROI_TOP_WIDTH_PCT) / 2), top_y)
    top_right = (int(width * (1 + config.ROI_TOP_WIDTH_PCT) / 2), top_y)

    vertices = np.array([[bottom_left, top_left, top_right, bottom_right]], dtype=np.int32)

    # Define a blank mask to start with
    mask = np.zeros_like(image)

    # Define a 3 channel or 1 channel color to fill the mask with depending on the input image
    if len(image.shape) > 2:
        channel_count = image.shape[2]  # i.e. 3 or 4 depending on your image
        ignore_mask_color = (255,) * channel_count
    else:
        ignore_mask_color = 255

    # Fill pixels inside the polygon defined by "vertices" with the fill color
    cv2.fillPoly(mask, vertices, ignore_mask_color)

    # Returning the image only where mask pixels are nonzero
    masked_image = cv2.bitwise_and(image, mask)
    return masked_image
