import cv2
from ultralytics import YOLO
import time
# Open the default camera
cam = cv2.VideoCapture(0)

# Get the default frame width and height
frame_width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Define the codec and create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output.mp4', fourcc, 20.0, (frame_width, frame_height))

#inicialise yolo model
model = YOLO("/home/frano/Documents/object_detection_yolo/runs/detect/train2/weights/best.pt")

while True:
    ret, frame = cam.read()

    # Write the frame to the output file
    out.write(frame)
    # Display the captured frame
    
    results = model(frame, classes=[0,1])
    res = results[0]
    
    #counter represents the number of people neaded to be in the screen for
    # the program to change state
    counter = 0

    for box in res.boxes:
        counter+=1
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        label = f"{res.names[cls]} {conf:.2f}"
        if counter >= 6:
            alpha = 0.5
            overlay = frame.copy()
            overlay[:] = (0, 0, 255)
            frame = cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0)
            label_warning = "Crowd!" 
            label_warning1 = "Sending information to"
            label_warning2 = "the server ..."
            cv2.rectangle(frame, (0,0),(900,900) ,(0,0,255), 2)
            cv2.putText(frame, label_warning, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255,255,255), 3)
            cv2.putText(frame, label_warning1, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255,255,255), 3)
            cv2.putText(frame, label_warning2, (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255,255,255), 3)

            cv2.imshow("YOLO Result", frame)
        #time.sleep(2.5)

        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, label, (x1, y2-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,250, 0), 2)
            cv2.imshow("YOLO Result", frame)
        #time.sleep(2.5)
            
    # Press 'q' to exit the loop
    if cv2.waitKey(1) == ord('q'):
        break

# Release the capture and writer objects
cam.release()
out.release()
cv2.destroyAllWindows()
