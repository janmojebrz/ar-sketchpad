import numpy as np
import cv2


class Shape3D:
    def __init__(self, vertices_2d):
        points = np.array(vertices_2d, dtype=np.float64)
        self.center = points.mean(axis=0)
        centered = points - self.center

        avg_radius = np.mean(np.linalg.norm(centered, axis=1))
        depth = max(avg_radius, 30)

        n = len(centered)
        front = np.hstack([centered, np.full((n, 1), depth / 2)])
        back = np.hstack([centered, np.full((n, 1), -depth / 2)])

        self.base_vertices = np.vstack([front, back])
        self.n = n

        self.angle_x = 0.0
        self.angle_y = 0.0
        self.scale = 1.0  # updated live based on hand distance from camera

        # Distinct colors so each side reads differently while rotating
        # (BGR format, since we're using OpenCV).
        self.front_color = (60, 180, 255)   # orange
        self.back_color = (255, 120, 60)    # blue
        self.side_color = (80, 220, 120)    # green

    def update_rotation(self, delta_x, delta_y, sensitivity=0.01):
        self.angle_y += delta_x * sensitivity
        self.angle_x += delta_y * sensitivity

    def set_scale(self, scale, min_scale=0.4, max_scale=2.5):
        self.scale = max(min_scale, min(max_scale, scale))

    def _rotation_matrix(self):
        cos_x, sin_x = np.cos(self.angle_x), np.sin(self.angle_x)
        cos_y, sin_y = np.cos(self.angle_y), np.sin(self.angle_y)

        rot_x = np.array([
            [1, 0, 0],
            [0, cos_x, -sin_x],
            [0, sin_x, cos_x],
        ])

        rot_y = np.array([
            [cos_y, 0, sin_y],
            [0, 1, 0],
            [-sin_y, 0, cos_y],
        ])

        return rot_y @ rot_x

    def _get_rotated_and_projected(self, screen_pos, focal_length=500):
        rotation = self._rotation_matrix()
        rotated = self.base_vertices @ rotation.T

        projected = []
        depths = []
        for (x, y, z) in rotated:
            depth = focal_length + z
            factor = focal_length / depth if depth != 0 else 1
            px = int(x * factor * self.scale + screen_pos[0])
            py = int(y * factor * self.scale + screen_pos[1])
            projected.append((px, py))
            depths.append(z)

        return projected, depths

    def _draw_grid_on_face(self, frame, corners, divisions=3, color=(255, 255, 255)):
        """Draws graph-paper-style lines across a quad face."""
        p0, p1, p2, p3 = [np.array(c, dtype=np.float64) for c in corners]

        for i in range(1, divisions):
            t = i / divisions
            start = p0 + (p1 - p0) * t
            end = p3 + (p2 - p3) * t
            cv2.line(frame, tuple(start.astype(int)), tuple(end.astype(int)), color, 1)

        for i in range(1, divisions):
            t = i / divisions
            start = p0 + (p3 - p0) * t
            end = p1 + (p2 - p1) * t
            cv2.line(frame, tuple(start.astype(int)), tuple(end.astype(int)), color, 1)

    def draw(self, frame, screen_pos, thickness=2, fill_opacity=0.55):
        points, depths = self._get_rotated_and_projected(screen_pos)
        n = self.n

        front_idx = list(range(n))
        back_idx = list(range(n, 2 * n))

        faces = []
        for i in range(n):
            j = (i + 1) % n
            face_pts = [points[front_idx[i]], points[front_idx[j]],
                        points[back_idx[j]], points[back_idx[i]]]
            avg_z = (depths[front_idx[i]] + depths[front_idx[j]] +
                     depths[back_idx[j]] + depths[back_idx[i]]) / 4
            faces.append((avg_z, "side", face_pts))

        front_face_pts = [points[i] for i in front_idx]
        back_face_pts = [points[i] for i in back_idx]
        faces.append((np.mean([depths[i] for i in front_idx]), "front", front_face_pts))
        faces.append((np.mean([depths[i] for i in back_idx]), "back", back_face_pts))

        # Draw farthest faces first so nearer ones appear correctly on top
        faces.sort(key=lambda f: f[0], reverse=True)

        overlay = frame.copy()
        for avg_z, kind, pts in faces:
            pts_array = np.array(pts, dtype=np.int32)
            if kind == "front":
                color = self.front_color
            elif kind == "back":
                color = self.back_color
            else:
                color = self.side_color
            cv2.fillPoly(overlay, [pts_array], color)

        cv2.addWeighted(overlay, fill_opacity, frame, 1 - fill_opacity, 0, dst=frame)

        for avg_z, kind, pts in faces:
            pts_array = np.array(pts, dtype=np.int32)
            cv2.polylines(frame, [pts_array], isClosed=True, color=(255, 255, 255), thickness=thickness)
            if len(pts) == 4:
                self._draw_grid_on_face(frame, pts, divisions=3, color=(255, 255, 255))