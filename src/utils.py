import json
from pathlib import Path

BASE_DIR = Path("data")


def get_processed_dir(session_name):
    processed_path = BASE_DIR / "processed" / session_name
    processed_path.mkdir(parents=True, exist_ok=True)
    return processed_path


def get_upload_dir(session_name):
    upload_path = BASE_DIR / "uploads" / session_name
    upload_path.mkdir(parents=True, exist_ok=True)
    return upload_path


def save_metadata(metadata, session_name):
    processed_path = get_processed_dir(session_name)
    output_path = processed_path / "metadata.json"
    with open(output_path, "w") as f:
        json.dump(metadata, f)
    return output_path


def load_metadata(metadata_file):
    return json.load(metadata_file)


def get_unique_classes_counts(metadata):
    unique_classes = set()
    count_options = {}

    for item in metadata:
        for cls in item['detections']:
            unique_classes.add(cls["class"])
            if cls["class"] not in count_options:
                count_options[cls["class"]] = set()
            count_options[cls["class"]].add(cls['count'])

    unique_classes = sorted(unique_classes)
    for cls in count_options:
        count_options[cls] = sorted(count_options[cls])
    return unique_classes, count_options