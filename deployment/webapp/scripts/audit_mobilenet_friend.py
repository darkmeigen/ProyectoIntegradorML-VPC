import requests
import sys
import os
import pandas as pd

def main():
    df = pd.read_csv("data/metadata/split.csv")
    val_df = df[df["split"] == "validation"]
    # Get 3 images
    images = ["data/raw/" + p for p in val_df["relative_path"].head(3)]
    
    for img_path in images:
        if not os.path.exists(img_path):
            continue
            
        with open(img_path, "rb") as f:
            file_bytes = f.read()
            
        files = {"image": ("test.jpg", file_bytes, "image/jpeg")}
        r_new = requests.post("http://localhost:8000/api/predict/mobilenetv2_friend_corrected", files=files)
        
        if r_new.status_code == 200:
            print(f"Success for {img_path}: {r_new.json()}")
        else:
            print(f"Failed for {img_path}: {r_new.status_code} - {r_new.text}")
            sys.exit(1)
            
if __name__ == "__main__":
    main()
