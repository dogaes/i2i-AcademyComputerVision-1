import cv2
import mediapipe as mp

# initialize mediapipe hands module
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# hand detector with specified parameters
# tracks up to 2 hands with a minimum detection and tracking confidence of 0.7
hands_detector = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)

# Define the indices for the fingertips of the thumb, index, middle, ring, and pinky fingers
FINGER_TIP_IDS = [4, 8, 12, 16, 20]

# Function to calculate the Euclidean distance between two points
def _distance(p1, p2):
    return ((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2) ** 0.5

def count_fingers(hand_landmarks, handedness_label):

    # Get the landmarks of the hand
    landmarks = hand_landmarks.landmark
    fingers_open = []

    thumb_tip = landmarks[4] # Thumb tip
    thumb_mcp = landmarks[2]  # Thumb MCP joint
    pinky_mcp = landmarks[17]  # Pinky MCP joint

    tip_distance = _distance(thumb_tip, pinky_mcp)
    base_distance = _distance(thumb_mcp, pinky_mcp)

    # For the thumb, we check if the tip is further away from the pinky MCP joint than the thumb MCP joint
    fingers_open.append(1 if tip_distance > base_distance * 1.1 else 0)

    # For the other fingers, we check if the tip is above the PIP joint (y-coordinate comparison)
    for tip_id in FINGER_TIP_IDS[1:]:
        tip_y = landmarks[tip_id].y
        pip_y = landmarks[tip_id - 2 ].y
        fingers_open.append(1 if tip_y < pip_y else 0)

    return fingers_open


def main():
    cap = cv2.VideoCapture(0)
    # Check if the webcam is opened correctly
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return
    
    print("Starting hand tracking. Press 'q' to quit.")

    # Start the webcam feed and process each frame
    while True:
        success, frame = cap.read()
        if not success:
            print("Error: Failed to read frame from webcam.")
            break

        # Flip the frame horizontally for a mirror effect
        frame = cv2.flip(frame,1)
        # Convert the BGR frame to RGB as Mediapipe requires RGB input
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands_detector.process(rgb_frame)

        total_fingers = 0

        # Draw hand landmarks and count fingers for each detected hand
        if results.multi_hand_landmarks:
            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )

                label = handedness.classification[0].label

                finger_states = count_fingers(hand_landmarks, label)
                total_fingers += sum(finger_states)

        # Display the total number of fingers detected on the frame
        cv2.rectangle(frame, (10, 10), (250, 80), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"Fingers Up: {total_fingers}",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3,
        )

        cv2.imshow("Real-Time Finger Counter", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()