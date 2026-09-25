import cv2
import mediapipe as mp


class HandTracker:
    def __init__(self, max_hands=1, detection_confidence=0.7, tracking_confidence=0.6):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    def process(self, frame_bgr):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self.hands.process(frame_rgb)

        height, width = frame_bgr.shape[:2]
        hands_landmarks = []

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                points = []
                for lm in hand_landmarks.landmark:
                    points.append((int(lm.x * width), int(lm.y * height)))
                hands_landmarks.append(points)

        return hands_landmarks

    @staticmethod
    def get_index_fingertip(points):
        if len(points) < 9:
            return None
        return points[8]

    @staticmethod
    def get_hand_size(points):
        """
        Rough pixel measurement of hand size -- bigger number means the
        hand is closer to the camera. Used to scale the 3D shape.
        """
        if len(points) < 10:
            return None
        wrist = points[0]
        middle_mcp = points[9]
        dx = wrist[0] - middle_mcp[0]
        dy = wrist[1] - middle_mcp[1]
        return (dx ** 2 + dy ** 2) ** 0.5

    @staticmethod
    def classify_gesture(points):
        if len(points) < 21:
            return "none"

        finger_joints = [(8, 6), (12, 10), (16, 14), (20, 18)]
        fingers_up = []

        for tip_idx, pip_idx in finger_joints:
            tip_y = points[tip_idx][1]
            pip_y = points[pip_idx][1]
            fingers_up.append(tip_y < pip_y)

        index_up, middle_up, ring_up, pinky_up = fingers_up

        if index_up and not middle_up and not ring_up and not pinky_up:
            return "point"
        if index_up and middle_up and ring_up and pinky_up:
            return "open_palm"
        if not index_up and not middle_up and not ring_up and not pinky_up:
            return "fist"

        return "none"