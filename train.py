from ultralytics import YOLO

# Modell laden (vorgefertigt)
model = YOLO("yolov8n.pt")

# Training starten
model.train(
    data="dataset/dataset.yaml",
    epochs=50,
    imgsz=640
)