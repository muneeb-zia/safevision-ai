from ultralytics import YOLO
from pathlib import Path

# ============================================================
# SAFEVISION AI — YOLOv8 Custom Training Script
# ============================================================

# Path to our merged dataset yaml
DATA_YAML = str(Path(__file__).parent.parent / "data" / "merged" / "data.yaml")

def train():
    print("🚀 SafeVision AI — Starting Training...")
    print(f"   Dataset: {DATA_YAML}")

    # Load YOLOv8 medium pretrained model
    # We start from pretrained weights (transfer learning)
    # instead of random weights — much faster and better results
    model = YOLO("yolov8m.pt")

    # Start training
    results = model.train(
        data=DATA_YAML,        # our merged dataset
        epochs=50,             # number of full passes through dataset
        imgsz=640,             # image size (640x640 is YOLO standard)
        batch=8,               # images processed at once (fits RTX 3050)
        name="safevision_v1",  # experiment name
        project="models",      # save to models/ folder
        device=0,              # 0 = use GPU (your RTX 3050)
        patience=15,           # stop early if no improvement for 15 epochs
        save=True,             # save best weights
        plots=True,            # generate training charts
        verbose=True,
    )

    print("\n✅ Training complete!")
    print(f"   Best model saved to: models/safevision_v1/weights/best.pt")

if __name__ == "__main__":
    train()