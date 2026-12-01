import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # workaround for the duplicate OpenMP error

from ultralytics import YOLO

if __name__ == "__main__":          # required on Windows
    model = YOLO("yolo11n.pt")      # smallest model, good for a CPU test
    model.train(
        data=r"C:\Users\srush\datasets\micromobility_split\data.yaml",
        epochs=3,                   # just to confirm it works
        imgsz=640,
        batch=8,
        workers=2,
        project="runs_micromobility",
        name="test_run",
    )