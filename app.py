import json, os, uuid, shutil
import nest_asyncio
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from deepface import DeepFace
import uvicorn
import threading

nest_asyncio.apply()

with open("model_config.json") as f:
    config = json.load(f)

os.makedirs("temp_images", exist_ok=True)

app = FastAPI(title="Face Authentication API")

@app.get("/")
def root():
    return {"status": "running", "message": "Use POST /verify to compare faces"}

@app.post("/verify")
async def verify_faces(
    image1: UploadFile = File(...),
    image2: UploadFile = File(...)
):
    img1_path = f"temp_images/{uuid.uuid4()}_1.jpg"
    img2_path = f"temp_images/{uuid.uuid4()}_2.jpg"
    try:
        with open(img1_path, "wb") as f: shutil.copyfileobj(image1.file, f)
        with open(img2_path, "wb") as f: shutil.copyfileobj(image2.file, f)

        result       = DeepFace.verify(
            img1_path        = img1_path,
            img2_path        = img2_path,
            model_name       = config["model_name"],
            detector_backend = config["detector_backend"],
            distance_metric  = config["distance_metric"]
        )
        verified     = result["verified"]
        distance     = result["distance"]
        similarity   = round(1 - distance, 4)
        facial_areas = result.get("facial_areas", {})

        return JSONResponse(content={
            "verification_result": "same person" if verified else "different person",
            "similarity_score"   : similarity,
            "distance"           : round(distance, 4),
            "threshold"          : result["threshold"],
            "bounding_boxes"     : {
                "image1": facial_areas.get("img1", {}),
                "image2": facial_areas.get("img2", {})
            },
            "model_used": config["model_name"]
        })
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"No face detected: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if os.path.exists(img1_path): os.remove(img1_path)
        if os.path.exists(img2_path): os.remove(img2_path)

def run():
    uvicorn.run(app, host="0.0.0.0", port=8000)

thread = threading.Thread(target=run, daemon=True)
thread.start()
print("API running on http://localhost:8000")
