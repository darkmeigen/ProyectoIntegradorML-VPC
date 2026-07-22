import requests
import json
import os
import sys
import time

def save_audit(name, data):
    out_dir = "deployment/webapp/audits/webapp_regression_before"
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/{name}", "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

def wait_for_backend(url="http://localhost:8000/api/health", retries=10):
    for i in range(retries):
        try:
            r = requests.get(url)
            if r.status_code == 200:
                print("Backend is up!")
                return True
        except:
            pass
        time.sleep(2)
    return False

def main():
    if not wait_for_backend():
        print("Backend not reachable!")
        sys.exit(1)

    # 1. Health
    r = requests.get("http://localhost:8000/api/health")
    health_data = r.json()
    save_audit("health.json", health_data)
    print("Health saved.")

    # 2. SAM Prediction (using an image from Validation)
    test_img = "non_existent" # Example
    if not os.path.exists(test_img):
        # find one
        import glob
        imgs = glob.glob("data/raw/*/*/*.*")
        if imgs:
            test_img = imgs[0]
        else:
            print("No test image found.")
            sys.exit(1)
            
    print(f"Testing with image {test_img}")
    with open(test_img, "rb") as f:
        files = {"file": f}
        r = requests.post("http://localhost:8000/api/predict", files=files)
        predict_data = r.json()
        save_audit("predict_sam_v1.json", predict_data)
        print("Prediction saved.")

if __name__ == "__main__":
    main()
