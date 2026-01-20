import cv2
import mediapipe as mp
import numpy
mp_hands=mp.solutions.hands   # hand detection ko access deta hai
mp_draw=mp.solutions.drawing_utils # hands pe 21 marks draw karta hai jo hand ko detect karta hai
hands=mp_hands.Hands(static_image_mode=False,max_num_hands=2,min_detection_confidence=0.7,min_tracking_confidence=0.7)
cap=cv2.VideoCapture(0)
while True:
    ret,frame=cap.read()
    if ret is False:
        break
    frame=cv2.flip(frame,1)
    rgb_frame=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)

    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
           mp_draw.draw_landmarks(frame,hand_landmarks,mp_hands.HAND_CONNECTIONS)
           index_finger_tip =hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
           h,w,_=frame.shape
           x=int(index_finger_tip.x * w)
           y=int(index_finger_tip.y * h)
           cv2.circle(frame, (x, y), 10, (255, 0, 0), -1)
           if index_finger_tip.y < hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].y:
               print("Thumbs Up Detected")
        cv2.imshow("Hand gesture recogntion",frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
           break

cap.release()
cv2.destroyAllWindows()

""""
        # result is op from mp model
        # we check if hands are detected which is done by Multi_hands_landmark
        # hand_landmarks represents one hand and has data of  21 key point
        # if there are two points the loop runs twice, if one hand it runs once
        # mp_draw.draw_landmark() draws landmarks and their function
        
        Suppose the camera detects 1 hand:

    Step 1: results.multi_hand_landmarks will contain a single hand's landmark data.
    Step 2: The loop runs once.
    Step 3: The landmarks and connections are drawn on the frame.

Suppose the camera detects 2 hands:

    Step 1: results.multi_hand_landmarks will contain two sets of landmark data.
    Step 2: The loop runs twice—once for each hand.
    Step 3: The landmarks and connections for both hands are drawn on the frame.
    
    hand_landmarks.landmark is a list of all 21 landmark for detected hand
    each landamrk represents a specific point on land eg wrist, joints , fingertips
     mp_hands.HandsLandmark.INDEX_FINGER_TIP: refers to landmark to tip of fingertip
     
           """







