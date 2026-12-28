import cv2
from deepface import DeepFace


def main():
    # Initialize the webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Webcam not found!")
        return

    print("Face Emotion Detection started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        try:
            # Analyze the frame for emotions
            results = DeepFace.analyze(
                frame,
                actions=["emotion"],
                enforce_detection=False,
                silent=True
            )

            # Handle both single and multiple faces
            if isinstance(results, list):
                faces = results
            else:
                faces = [results]

            for face in faces:
                # Get the face region
                region = face.get("region", {})
                x = region.get("x", 0)
                y = region.get("y", 0)
                w = region.get("w", 0)
                h = region.get("h", 0)

                # Get the dominant emotion
                dominant_emotion = face.get("dominant_emotion", "Unknown")

                # Draw a bounding box around the face
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

                # Put the emotion label above the face
                cv2.putText(
                    frame,
                    dominant_emotion,
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2
                )

        except Exception as e:
            pass

        # Show the resulting frame
        cv2.imshow("Face Emotion Detection", frame)

        # Exit if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()