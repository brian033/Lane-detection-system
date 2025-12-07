from abc import ABC, abstractmethod

class LaneDetector(ABC):
    """
    Abstract Base Class for Lane Detectors.
    This allows us to easily swap implementations (e.g., Hough vs. Sliding Window)
    without changing the main application logic.
    """

    @abstractmethod
    def detect(self, frame, params=None):
        """
        Detects lane lines in the given frame.

        Args:
            frame: The input video frame (BGR).

        Returns:
            tuple: (left_line, right_line, intermediates)
                   intermediates is a dict of debug images.
        """
        pass
