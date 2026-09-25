import numpy as np
import cv2


class ShapeDrawer:
    def __init__(self, min_points=15, smoothing=5):
        self.raw_points = []
        self.smoothed_points = []
        self.min_points = min_points
        self.smoothing = smoothing
        self.snapped_shape = None

    def add_point(self, point):
        self.raw_points.append(point)
        window = self.raw_points[-self.smoothing:]
        avg_x = int(sum(p[0] for p in window) / len(window))
        avg_y = int(sum(p[1] for p in window) / len(window))
        self.smoothed_points.append((avg_x, avg_y))

    def reset(self):
        self.raw_points = []
        self.smoothed_points = []
        self.snapped_shape = None

    def has_drawing(self):
        return len(self.smoothed_points) >= self.min_points

    def finalize_shape(self):
        """
        Called once when the user switches out of draw mode. Takes
        whatever was drawn so far and simplifies it into a clean polygon.
        """
        if not self.has_drawing():
            return None

        points_array = np.array(self.smoothed_points, dtype=np.int32)

        epsilon = 0.02 * cv2.arcLength(points_array, closed=True)
        approx = cv2.approxPolyDP(points_array, epsilon, closed=True)

        vertices = [tuple(p[0]) for p in approx]

        if len(vertices) < 3 or len(vertices) > 8:
            x, y, w, h = cv2.boundingRect(points_array)
            vertices = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]

        self.snapped_shape = vertices
        return vertices

    def draw_raw_path(self, frame):
        if len(self.smoothed_points) < 2:
            return
        pts = np.array(self.smoothed_points, dtype=np.int32)
        cv2.polylines(frame, [pts], isClosed=False, color=(0, 200, 255), thickness=3)