from ultralytics import YOLO
from pathlib import Path
from PIL import Image
from src.config import load_config


class YOLOv11Inference:
    def __init__(self, model_name, device='cpu'):
        self.model = YOLO(model_name)
        self.device = device
        self.model.to(device)

        config = load_config()
        self.conf_threshold = config['model']['conf_threshold']
        self.extensions = config['data']['image_extensions']

    def process_image(self, image_path):
        results = self.model.predict(
            source=image_path,
            conf=self.conf_threshold,
            device=self.device
        )

        detection = []
        class_counts = {}

        for result in results:
            for box in result.boxes:
                cls = result.names[int(box.cls)]
                conf = float(box.conf)
                bbox = box.xyxy[0].tolist()

                detection.append({
                    'class': cls,
                    'confidence': conf,
                    'bbox': bbox,
                    'count': 1
                })

                class_counts[cls] = class_counts.get(cls, 0) + 1

        for det in detection:
            det['count'] = class_counts[det['class']]

        return {
            'image_path': str(image_path),
            'detections': detection,
            'total_objects': len(detection),
            'unique_class': list(class_counts.keys()),
            'class_counts': class_counts
        }

    def process_directory(self, directory):
        # Rakha hai agar kabhi local/offline directory se test karna ho
        metadata = []
        patterns = [f"*{ext}" for ext in self.extensions]

        image_paths = []
        for pattern in patterns:
            image_paths.extend(Path(directory).glob(pattern))

        for img_path in image_paths:
            try:
                metadata.append(self.process_image(img_path))
            except Exception as e:
                print(f"Error processing {img_path}: {str(e)}")
                continue
        return metadata

    def process_uploaded_files(self, uploaded_files, save_dir):
        """
        uploaded_files: Streamlit st.file_uploader() se aayi list
        save_dir: jahan uploaded images server pe save hongi (Path object)
        """
        metadata = []
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        for uploaded_file in uploaded_files:
            try:
                image_path = save_dir / uploaded_file.name
                image = Image.open(uploaded_file)
                image.save(image_path)
                metadata.append(self.process_image(image_path))
            except Exception as e:
                print(f"Error processing {uploaded_file.name}: {str(e)}")
                continue

        return metadata