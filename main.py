import numpy as np
import cv2 as cv
import face_recognition

cap = cv.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Face detection started! Press 'q' to quit.")

while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    # if frame is read correctly ret is True
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break
    
    # Flip the frame horizontally for mirror effect
    frame = cv.flip(frame, 1)
    
    # Detect faces in the frame
    face_locations = face_recognition.face_locations(frame)
    
    display_frame = frame.copy()# Draw rectangles around detected faces
    for (top, right, bottom, left) in face_locations:
        cv.rectangle(display_frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv.putText(display_frame, f'Face', (left, top - 10), cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Display the resulting frame
    cv.imshow('Face Detection', display_frame)
    key = cv.waitKey(1)
    if key == ord('z'):
        cv.imwrite('face.jpg', frame)
        print("Face captured successfully!")
    elif key == ord('q'):
        break
    
 
# When everything done, release the capture
cap.release()
cv.destroyAllWindows()