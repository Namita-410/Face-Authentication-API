import json
from deepface import DeepFace

config = {
    "model_name"      : "Facenet",
    "detector_backend": "opencv",
    "distance_metric" : "cosine",
    "threshold"       : 0.40
}

with open("model_config.json", "w") as f:
    json.dump(config, f, indent=4)

print("Building Facenet model...")
DeepFace.build_model("Facenet")
print("Model ready!")
print("Config saved to model_config.json")
