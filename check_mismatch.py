import pandas as pd
import requests
import json
import os

df = pd.read_csv('data/metadata/split.csv')
val_df = df[df['split'] == 'validation']
preds = pd.read_csv('results/cnn/experiments/mobilenetv2_friend/seed_42/predictions_validation.csv')

for idx, row in val_df.iterrows():
    img_path = 'data/raw/' + row['relative_path']
    if not os.path.exists(img_path): continue
    
    with open(img_path, 'rb') as f:
        r = requests.post('http://localhost:8000/api/predict/mobilenetv2_friend_corrected', files={'image': ('test.jpg', f, 'image/jpeg')})
    
    if r.status_code == 200:
        api_pred = r.json()['predicted_class']
        orig_pred = preds[preds['image_id'] == row['image_id']]['pred_class'].values[0]
        if api_pred != orig_pred:
            print(f"Mismatch: {row['image_id']} - API: {api_pred}, Original: {orig_pred}")
