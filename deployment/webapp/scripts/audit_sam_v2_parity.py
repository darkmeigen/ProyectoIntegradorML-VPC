import requests
import json
import sys
import os
import time
import pandas as pd

def wait_for_backend(url="http://localhost:8000/api/health", retries=10):
    for i in range(retries):
        try:
            r = requests.get(url)
            if r.status_code == 200:
                return True
        except:
            pass
        time.sleep(2)
    return False

def main():
    if not wait_for_backend():
        print("Backend not reachable!")
        sys.exit(1)

    df = pd.read_csv("data/metadata/split.csv")
    val_df = df[df["split"] == "validation"]
    images = ["data/raw/" + p for p in val_df["relative_path"]]
    
    passed = 0
    failed = 0
    
    for img_path in images:
        if not os.path.exists(img_path):
            continue
            
        with open(img_path, "rb") as f:
            file_bytes = f.read()
            
        # Old endpoint (two steps)
        files = {"image": ("test.jpg", file_bytes, "image/jpeg")}
        r_detect = requests.post("http://localhost:8000/api/predict/sam_v2_face_crop/detect-face", files=files)
        
        # If detection fails, then both should fail or old failed
        if r_detect.status_code != 200:
            # Let's check new endpoint. It should also fail.
            files = {"image": ("test.jpg", file_bytes, "image/jpeg")}
            r_new = requests.post("http://localhost:8000/api/predict/sam_v2_face_crop", files=files)
            if r_new.status_code != 200:
                # Both failed, which is expected (e.g. no face)
                passed += 1
            else:
                print(f"Mismatch for {img_path}: Old failed but new succeeded.")
                failed += 1
            continue
            
        token = r_detect.json()["crop_token"]
        r_old = requests.post("http://localhost:8000/api/predict/sam_v2_face_crop/predict", json={"crop_token": token})
        
        if r_old.status_code != 200:
            print(f"Old predict failed for {img_path}: {r_old.text}")
            failed += 1
            continue
            
        old_res = r_old.json()
        
        # New endpoint (one step)
        files = {"image": ("test.jpg", file_bytes, "image/jpeg")}
        r_new = requests.post("http://localhost:8000/api/predict/sam_v2_face_crop", files=files)
        if r_new.status_code != 200:
            print(f"New endpoint failed for {img_path}: {r_new.text}")
            failed += 1
            continue
        new_res = r_new.json()
        
        # Compare
        if old_res["predicted_class"] != new_res["predicted_class"]:
            print(f"Mismatch in argmax for {img_path}: {old_res['predicted_class']} vs {new_res['predicted_class']}")
            failed += 1
            continue
            
        diffs = []
        for cls, prob in old_res["probabilities"].items():
            new_prob = new_res["probabilities"].get(cls, 0)
            diffs.append(abs(prob - new_prob))
            
        max_diff = max(diffs)
        if max_diff > 1e-4:
            print(f"Mismatch in probabilities for {img_path}. Max diff: {max_diff}")
            failed += 1
            continue
            
        passed += 1

    print(f"SAM v2 Parity Test Completed. Passed: {passed}, Failed: {failed}")
    if failed > 0:
        sys.exit(1)
        
if __name__ == "__main__":
    main()
