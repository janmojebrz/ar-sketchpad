import cv2

from hand_tracker import HandTracker
from PyProjects.shape_drawer import ShapeDrawer
from PyProjects.shape3d import Shape3D


def main():
    print("Starting camera...")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Could not open the camera.")
        return

    tracker = HandTracker()
    drawer = ShapeDrawer()
    shape3d = None
    baseline_hand_size = None

    last_hand_pos = None
    mode = "draw"

    required_stable_frames = 5
    stable_gesture = "none"
    stable_count = 0
    last_seen_gesture = "none"

    print("AR Sketchpad running. Press 'q' in the video window to quit.")

    while True:
        success, frame = cap.read()
        if not success:
            print("Failed to read from camera.")
            break

        frame = cv2.flip(frame, 1)
        hands = tracker.process(frame)

        raw_gesture = "none"
        fingertip = None
        hand_size = None

        if hands:
            points = hands[0]
            raw_gesture = tracker.classify_gesture(points)
            fingertip = tracker.get_index_fingertip(points)
            hand_size = tracker.get_hand_size(points)

        if raw_gesture == last_seen_gesture:
            stable_count += 1
        else:
            stable_count = 1
            last_seen_gesture = raw_gesture

        if stable_count >= required_stable_frames:
            stable_gesture = raw_gesture

        if stable_gesture == "fist":
            drawer.reset()
            shape3d = None
            baseline_hand_size = None
            mode = "draw"

        elif stable_gesture == "point":
            mode = "draw"
            if fingertip is not None:
                drawer.add_point(fingertip)

        elif stable_gesture == "open_palm":
            if shape3d is None and drawer.has_drawing():
                vertices = drawer.finalize_shape()
                if vertices:
                    shape3d = Shape3D(vertices)
                    baseline_hand_size = hand_size  # "neutral" distance = scale 1.0
            mode = "rotate"

        # ---- Rotate mode: hand movement spins it, hand distance scales it ----
        if mode == "rotate" and shape3d is not None and fingertip is not None:
            if last_hand_pos is not None:
                dx = fingertip[0] - last_hand_pos[0]
                dy = fingertip[1] - last_hand_pos[1]
                shape3d.update_rotation(dx, dy)
            last_hand_pos = fingertip

            if hand_size is not None and baseline_hand_size:
                shape3d.set_scale(hand_size / baseline_hand_size)
        else:
            last_hand_pos = None

        if mode == "draw":
            drawer.draw_raw_path(frame)
        if shape3d is not None:
            h, w = frame.shape[:2]
            shape3d.draw(frame, screen_pos=(w // 2, h // 2))

        if fingertip is not None:
            cv2.circle(frame, fingertip, 8, (0, 0, 255), -1)

        cv2.putText(frame, f"Mode: {mode.upper()}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, "Point = draw | Open palm = rotate/scale | Fist = clear",
                    (10, frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("AR Sketchpad", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()