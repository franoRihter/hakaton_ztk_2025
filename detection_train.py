from ultralytics import YOLO

#load a COCO-pretrained YOLOn model

model = YOLO("yolo11n.pt")

results = model.train(data="coco8.yaml", epochs = 100, imgsz=640 )
results = model("path/to/bus.jpg")
