import os
import torch
import cv2

class HelmetDetector:
    def __init__(self, model_path=None):
        base = os.path.dirname(os.path.abspath(__file__))
        repo = os.path.join(base, '..', 'yolov5', 'yolov5-master')
        if model_path is None:
            model_path = os.path.join(base, 'models', 'best.pt')

        self.model = torch.hub.load(
            repo, 'custom',
            path=model_path,
            source='local',
            trust_repo=True
        )

    def detect(self, image_path):
        frame = cv2.imread(image_path)
        results = self.model(frame)
        annotated = results.render()[0]
        df = results.pandas().xyxy[0]
        helmet = sum(1 for _, row in df.iterrows() if 'no' not in str(row['name']).lower())
        no_helmet = sum(1 for _, row in df.iterrows() if 'no' in str(row['name']).lower())
        return annotated, helmet, no_helmet