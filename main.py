import cv2
import mediapipe as mp
import os


VIDEO_PATH = "./data/4540398-hd_1080_1920_25fps.mp4"
OUTPUT_DIR = "./output"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def smooth_box(prev_box, new_box, alpha=0.7):
    if prev_box is None:
        return new_box

    x1 = int(alpha * prev_box[0] + (1 - alpha) * new_box[0])
    y1 = int(alpha * prev_box[1] + (1 - alpha) * new_box[1])
    x2 = int(alpha * prev_box[2] + (1 - alpha) * new_box[2])
    y2 = int(alpha * prev_box[3] + (1 - alpha) * new_box[3])

    return (x1, y1, x2, y2)


def main():

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Cannot open video.")
        return

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = cv2.VideoWriter(
        os.path.join(OUTPUT_DIR, "output.mp4"),
        fourcc,
        fps,
        (width, height)
    )

    mp_face_detection = mp.solutions.face_detection

    prev_box = None
    lost_frames = 0
    max_lost = 10  # tolerate detection loss for 10 frames

    with mp_face_detection.FaceDetection(
            min_detection_confidence=0.4,
            model_selection=1
    ) as face_detection:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            H, W, _ = frame.shape
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_detection.process(img_rgb)

            current_box = None

            if results.detections:
                detection = results.detections[0]  # assume single main face
                bbox = detection.location_data.relative_bounding_box

                x1 = int(max(0, bbox.xmin * W))
                y1 = int(max(0, bbox.ymin * H))
                w = int(bbox.width * W)
                h = int(bbox.height * H)

                x2 = min(W, x1 + w)
                y2 = min(H, y1 + h)

                # Expand box (padding)
                pad = 30
                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(W, x2 + pad)
                y2 = min(H, y2 + pad)

                current_box = (x1, y1, x2, y2)
                lost_frames = 0
            else:
                lost_frames += 1

            # Use previous box if detection lost briefly
            if current_box is None and prev_box is not None and lost_frames < max_lost:
                current_box = prev_box

            # Smooth bounding box
            if current_box is not None:
                smoothed_box = smooth_box(prev_box, current_box)
                prev_box = smoothed_box

                x1, y1, x2, y2 = smoothed_box

                face_region = frame[y1:y2, x1:x2]
                blurred = cv2.GaussianBlur(face_region, (51, 51), 0)
                frame[y1:y2, x1:x2] = blurred

            out.write(frame)
            cv2.imshow("Face Blur - Stable", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()