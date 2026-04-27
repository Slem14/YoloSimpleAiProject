from ultralytics import YOLO

# Dein trainiertes Modell laden
model = YOLO("runs/detect/train-2/weights/best.pt")

# Test auf Bild
results = model.predict(
    source="dataset/val/images",   # dein Bilderordner
    show=True          # zeigt Ergebnis direkt
)