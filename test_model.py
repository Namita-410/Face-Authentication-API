import json
from deepface import DeepFace
from google.colab import files

with open("model_config.json") as f:
    config = json.load(f)

def predict(img1_path, img2_path):
    result = DeepFace.verify(
        img1_path        = img1_path,
        img2_path        = img2_path,
        model_name       = config["model_name"],
        detector_backend = config["detector_backend"],
        distance_metric  = config["distance_metric"],
        enforce_detection= True
    )
    verified         = result["verified"]
    distance         = result["distance"]
    similarity_score = round(1 - distance, 4)
    facial_areas     = result.get("facial_areas", {})
    verdict          = "SAME PERSON" if verified else "DIFFERENT PERSON"

    print("="*50)
    print(f"  RESULT       : {verdict}")
    print(f"  Similarity   : {similarity_score}")
    print(f"  Distance     : {round(distance,4)}")
    print(f"  Threshold    : {result['threshold']}")
    print(f"  Face 1 box   : {facial_areas.get('img1', {})}")
    print(f"  Face 2 box   : {facial_areas.get('img2', {})}")
    print("="*50)
    return result

print("Upload Image 1:")
uploaded1 = files.upload()
img1 = list(uploaded1.keys())[0]

print("Upload Image 2:")
uploaded2 = files.upload()
img2 = list(uploaded2.keys())[0]

predict(img1, img2)
