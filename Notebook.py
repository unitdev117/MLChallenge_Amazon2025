# Setup
!pip install -q lightgbm[gpu] tqdm scipy scikit-learn

import pandas as pd
import numpy as np
import re, time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from lightgbm import LGBMRegressor
from scipy.sparse import hstack
from tqdm import tqdm
from google.colab import files

# Upload datasets
print("Upload train.csv:")
uploaded_train = files.upload()

print("\nUpload test.csv:")
uploaded_test = files.upload()


from scipy.sparse import hstack, csr_matrix
train = pd.read_csv(list(uploaded_train.keys())[0])
test = pd.read_csv(list(uploaded_test.keys())[0])

print(f"\nTrain shape: {train.shape}")
print(f"Test shape : {test.shape}")

# Text cleaning
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[\n\r]', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("\nCleaning text...")
tqdm.pandas(desc="Cleaning text")
start_clean = time.time()

train["catalog_content_clean"] = train["catalog_content"].progress_apply(clean_text)
test["catalog_content_clean"] = test["catalog_content"].progress_apply(clean_text)

print(f"Text cleaning completed in {(time.time()-start_clean)/60:.2f} min")

# Basic numeric features
train["text_len"] = train["catalog_content_clean"].str.len()
test["text_len"] = test["catalog_content_clean"].str.len()
train["word_count"] = train["catalog_content_clean"].str.split().apply(len)
test["word_count"] = test["catalog_content_clean"].str.split().apply(len)

# TF-IDF feature extraction
print("\nExtracting TF-IDF features...")
start_tfidf = time.time()

vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1, 2))
X_tfidf = vectorizer.fit_transform(tqdm(train["catalog_content_clean"], desc="Fitting TF-IDF"))
X_test_tfidf = vectorizer.transform(tqdm(test["catalog_content_clean"], desc="Transforming Test"))

print(f"TF-IDF completed in {(time.time()-start_tfidf)/60:.2f} min")

# Combine sparse and numeric features
X_train_full = hstack([X_tfidf, np.array(train[["text_len", "word_count"]])])
X_test_full = hstack([X_test_tfidf, np.array(test[["text_len", "word_count"]])])

X_train_full = csr_matrix(X_train_full)
X_test_full = csr_matrix(X_test_full)

y = train["price"]

# Train/validation split
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y, test_size=0.05, random_state=42
)

# SMAPE metric
def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_true - y_pred) / denom
    diff[denom == 0] = 0.0
    return np.mean(diff) * 100

# GPU LightGBM training
print("\nTraining LightGBM on GPU...")

n_rounds = 500
model = LGBMRegressor(
    n_estimators=n_rounds,
    learning_rate=0.07,
    num_leaves=64,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    device_type="gpu",
    gpu_platform_id=0,
    gpu_device_id=0,
    max_bin=255,
    n_jobs=-1
)

start_train = time.time()

def train_progress_callback(env):
    if env.iteration % 50 == 0 or env.iteration == n_rounds - 1:
        preds = env.model.predict(X_val)
        score = smape(y_val.values, preds)
        elapsed = time.time() - start_train
        est_total = (elapsed / (env.iteration + 1)) * n_rounds
        eta = max(est_total - elapsed, 0)
        print(f"[Train {env.iteration:4d}/{n_rounds}] SMAPE: {score:.2f}% | ETA: {eta/60:.1f} min")

model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    eval_metric="mae",
    callbacks=[train_progress_callback]
)

print(f"GPU training completed in {(time.time()-start_train)/60:.2f} min")

# Validation SMAPE
val_preds = model.predict(X_val)
val_smape = smape(y_val.values, val_preds)
print(f"Validation SMAPE: {val_smape:.2f}%")

# Full retraining
print("\nRetraining on full dataset...")
start_retrain = time.time()

def retrain_callback(env):
    if env.iteration % 50 == 0 or env.iteration == n_rounds - 1:
        elapsed = time.time() - start_retrain
        est_total = (elapsed / (env.iteration + 1)) * n_rounds
        eta = max(est_total - elapsed, 0)
        print(f"[Retrain {env.iteration:4d}/{n_rounds}] ETA: {eta/60:.1f} min")

model.fit(
    X_train_full, y,
    eval_set=[(X_train_full, y)],
    eval_metric="mae",
    callbacks=[retrain_callback]
)

print(f"Full retraining completed in {(time.time()-start_retrain)/60:.2f} min")

# Prediction
print("\nPredicting on test set...")
start_pred = time.time()
test_preds = np.zeros(test.shape[0])
batch_size = 5000

for i in tqdm(range(0, len(test), batch_size), desc="Predicting"):
    end = min(i + batch_size, len(test))
    test_preds[i:end] = model.predict(X_test_full[i:end])

test_preds = np.maximum(test_preds, 0)
print(f"Predictions completed in {(time.time()-start_pred)/60:.2f} min")

# Save submission
print("\nSaving submission file...")
start_csv = time.time()

output_path = "test_out.csv"
with open(output_path, "w") as f:
    f.write("sample_id,price\n")
    for sid, price in tqdm(zip(test["sample_id"], test_preds), total=len(test), desc="Writing CSV"):
        f.write(f"{sid},{price}\n")

print(f"CSV saved in {(time.time()-start_csv):.2f} sec")
files.download("test_out.csv")

# Summary
total_time = time.time() - start_clean
print("\nSummary of run:")
print(f"Cleaning: {(start_tfidf-start_clean)/60:.2f} min")
print(f"TF-IDF: {(start_train-start_tfidf)/60:.2f} min")
print(f"Training + Retraining: {(time.time()-start_train)/60:.2f} min")
print(f"Prediction + Save: {(time.time()-start_pred)/60:.2f} min")
print(f"Total runtime: {total_time/60:.2f} min")


# Setup
!pip install -q torch torchvision pillow ftfy regex tqdm lightgbm git+https://github.com/openai/CLIP.git

# Imports
import os, time, torch, clip, requests
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
from scipy.sparse import hstack, csr_matrix
from lightgbm import LGBMRegressor

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Download images
def download_images(df, folder):
    os.makedirs(folder, exist_ok=True)
    start_time = time.time()
    print(f"\nDownloading {len(df)} images to '{folder}'...")
    success, fail = 0, 0
    for i, (sid, url) in tqdm(enumerate(zip(df["sample_id"], df["image_link"])),
                              total=len(df), desc=f"Downloading {folder}"):
        path = os.path.join(folder, f"{sid}.jpg")
        if not os.path.exists(path):
            try:
                resp = requests.get(url, timeout=10)
                if resp.status_code == 200:
                    with open(path, "wb") as f:
                        f.write(resp.content)
                    success += 1
                else:
                    fail += 1
            except Exception:
                fail += 1
        if (i + 1) % 5000 == 0 or (i + 1) == len(df):
            pct = 100 * (i + 1) / len(df)
            elapsed = (time.time() - start_time) / 60
            print(f"{pct:5.1f}% complete — {elapsed:.1f} min elapsed.")
    print(f"Download finished — {success} OK, {fail} failed.\n")

download_images(train, "train_images")
download_images(test, "test_images")


# Extract CLIP image embeddings
print("\nLoading CLIP (ViT-B/32) model...")
import torch, os, time, numpy as np, pandas as pd
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader

# Load CLIP on GPU
model, preprocess = clip.load("ViT-B/32", device=device)
model.eval()

# Custom dataset for parallel image loading
class ImageFolderDataset(Dataset):
    def __init__(self, image_folder):
        self.image_folder = image_folder
        self.files = sorted(os.listdir(image_folder))
    def __len__(self):
        return len(self.files)
    def __getitem__(self, idx):
        fname = self.files[idx]
        sid = os.path.splitext(fname)[0]
        try:
            img = Image.open(os.path.join(self.image_folder, fname)).convert("RGB")
            img_tensor = preprocess(img)
        except Exception:
            img_tensor = torch.zeros(3, 224, 224)
        return sid, img_tensor

# Batched embedding extraction
def extract_embeddings_fast(image_folder, output_csv, batch_size=128, num_workers=4):
    dataset = ImageFolderDataset(image_folder)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=True)

    all_ids, all_embeds = [], []
    start = time.time()
    print(f"Extracting embeddings for {len(dataset)} images (batch={batch_size}, workers={num_workers})")

    for i, batch in enumerate(tqdm(loader, desc=f"Encoding {image_folder}")):
        sids, imgs = batch
        imgs = imgs.to(device, non_blocking=True)
        with torch.no_grad():
            emb = model.encode_image(imgs)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        all_embeds.append(emb.cpu().numpy())
        all_ids.extend(sids)

        if (i + 1) % 50 == 0:
            pct = 100 * (i + 1) * batch_size / len(dataset)
            elapsed = (time.time() - start) / 60
            print(f"{min(pct,100):5.1f}% complete — {elapsed:.1f} min elapsed")

    arr = np.vstack(all_embeds)
    df_out = pd.DataFrame(arr)
    df_out.insert(0, "sample_id", all_ids)
    df_out.to_csv(output_csv, index=False)
    print(f"Saved {output_csv} ({df_out.shape[0]}×{df_out.shape[1]-1} features)")
    print(f"Total time: {(time.time()-start)/60:.2f} min")
    return df_out

# Generate embeddings for both sets
train_img_emb = extract_embeddings_fast("train_images", "train_image_embeddings.csv", batch_size=128, num_workers=4)
test_img_emb = extract_embeddings_fast("test_images", "test_image_embeddings.csv", batch_size=128, num_workers=4)


# Merge image and text features
print("\nMerging image embeddings with text features...")

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix

def ensure_sample_id(df, source_name):
    # Ensure the dataframe has a 'sample_id' column
    if "sample_id" not in df.columns:
        print(f"'sample_id' column missing in {source_name}, attempting to restore...")
        first_col = df.columns[0]
        if isinstance(first_col, str) and first_col.lower().startswith("unnamed"):
            df = df.rename(columns={first_col: "sample_id"})
        else:
            if df[first_col].dtype in [object, str, int, np.int64, np.float64]:
                df = df.rename(columns={first_col: "sample_id"})
                print(f"Renamed first column to 'sample_id' for {source_name}.")
            else:
                df.insert(0, "sample_id", [str(i) for i in range(len(df))])
                print(f"Generated sequential sample_id for {source_name}.")
    return df

# Ensure IDs exist in embedding dataframes
train_img_emb = ensure_sample_id(train_img_emb, "train_img_emb")
test_img_emb = ensure_sample_id(test_img_emb, "test_img_emb")

def align_embeddings(df_main, df_emb):
    # Align embeddings with the main dataframe order
    df_emb = df_emb.set_index("sample_id")
    df_main["sample_id"] = df_main["sample_id"].astype(str)
    aligned = df_emb.reindex(df_main["sample_id"])
    missing = aligned.isna().any(axis=1).sum()
    if missing > 0:
        print(f"{missing} samples missing embeddings, filled with zeros.")
        aligned = aligned.fillna(0)
    return aligned.astype(np.float32).reset_index(drop=True)

# Align embeddings with dataset order
train_img_emb = align_embeddings(train, train_img_emb)
test_img_emb = align_embeddings(test, test_img_emb)

# Combine TF-IDF, image embeddings, and numeric features
X_train_mm = hstack([
    X_train_full,
    csr_matrix(train_img_emb.values.astype(np.float32)),
    np.array(train[["text_len", "word_count"]], dtype=np.float32)
])
X_test_mm = hstack([
    X_test_full,
    csr_matrix(test_img_emb.values.astype(np.float32)),
    np.array(test[["text_len", "word_count"]], dtype=np.float32)
])

X_train_mm = csr_matrix(X_train_mm)
X_test_mm = csr_matrix(X_test_mm)
y_mm = train["price"]

print(f"Multimodal feature matrix built with {X_train_mm.shape[1]} features.")


# Train LightGBM on multimodal features (GPU)
print("\nTraining LightGBM on text + image features...")

from lightgbm import LGBMRegressor
import time
from sklearn.model_selection import train_test_split

# Define model
n_rounds = 500
model_mm = LGBMRegressor(
    n_estimators=n_rounds,
    learning_rate=0.07,
    num_leaves=64,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    device_type="gpu",
    gpu_platform_id=0,
    gpu_device_id=0,
    max_bin=255,
    n_jobs=-1
)

# SMAPE metric
def smape(y_true, y_pred):
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    diff = np.abs(y_true - y_pred) / denom
    diff[denom == 0] = 0.0
    return np.mean(diff) * 100

# Validation split
X_train_mm_sub, X_val_mm, y_train_mm_sub, y_val_mm = train_test_split(
    X_train_mm, y_mm, test_size=0.05, random_state=42
)

# Progress callback
start_train = time.time()
def train_progress_callback(env):
    if env.iteration % 50 == 0 or env.iteration == n_rounds - 1:
        preds = env.model.predict(X_val_mm)
        score = smape(y_val_mm.values, preds)
        elapsed = time.time() - start_train
        est_total = (elapsed / (env.iteration + 1)) * n_rounds
        eta = max(est_total - elapsed, 0)
        print(f"[Train {env.iteration:4d}/{n_rounds}] SMAPE: {score:.2f}% | ETA: {eta/60:.1f} min")

# Train model
model_mm.fit(
    X_train_mm_sub,
    y_train_mm_sub,
    eval_set=[(X_val_mm, y_val_mm)],
    eval_metric="mae",
    callbacks=[train_progress_callback],
)

print(f"\nMultimodal GPU training completed in {(time.time()-start_train)/60:.2f} min")


# Validation and runtime summary
import time

print("\nEvaluating multimodal model performance...")

# Evaluate SMAPE on validation set
val_preds_mm = model_mm.predict(X_val_mm)
val_smape_mm = smape(y_val_mm.values, val_preds_mm)
print(f"Validation SMAPE (multimodal model): {val_smape_mm:.2f}%")

# Runtime summary
total_runtime = (time.time() - start_train) / 60
print("\nSummary of Phase 2 run:")
print(f"GPU training time       : {(time.time() - start_train)/60:.2f} min")
print(f"Prediction batch time   : ≈ {len(test) / 5000:.1f} batches of 5,000 samples")
print(f"Final output file       : test_out_multimodal.csv")
print(f"Total runtime (approx.) : {total_runtime:.2f} min")

print("\nPhase 2 (Text + Image) model training complete and submission-ready.")


# Final prediction, save, and download
from tqdm import tqdm
from google.colab import files
import numpy as np
import time

print("\nGenerating final predictions using multimodal model...")

start_pred = time.time()
test_preds = np.zeros(test.shape[0])
batch_size = 5000

# Batch-wise prediction
for i in tqdm(range(0, len(test), batch_size), desc="Predicting"):
    end = min(i + batch_size, len(test))
    test_preds[i:end] = model_mm.predict(X_test_mm[i:end])

# Clip negative predictions
test_preds = np.maximum(test_preds, 0)
print(f"\nPredictions completed in {(time.time() - start_pred)/60:.2f} min")

# Save predictions to CSV
output_path = "test_out.csv"
with open(output_path, "w") as f:
    f.write("sample_id,price\n")
    for sid, price in tqdm(zip(test["sample_id"], test_preds),
                           total=len(test), desc="Writing CSV"):
        f.write(f"{sid},{price}\n")

print(f"\nSubmission file saved as '{output_path}' ({len(test_preds)} rows)")

# Trigger download in Colab
files.download(output_path)
print("\nFile download started; check your browser’s download bar.")
