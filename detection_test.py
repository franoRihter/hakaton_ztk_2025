from ultralytics import YOLO
import cv2

# Load model
model = YOLO("/home/frano/Documents/object_detection_yolo/runs/detect/train2/weights/best.pt")  # or yolov9c.pt, your custom model, etc.

# Load image
img = cv2.imread("test_images/osobe_skale.jpeg")

# Run YOLO
results = model(img)

# Extract detections from first result
res = results[0]

# Draw boxes using OpenCV
for box in res.boxes:
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    conf = float(box.conf[0])
    cls = int(box.cls[0])
    label = f"{res.names[cls]} {conf:.2f}"

    # Draw rectangle
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Draw label
    cv2.putText(img, label, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# Show result
cv2.imshow("YOLO Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
