# NOTE: The reported results come from "Diabetes Detection Model.ipynb".
# This script repeats the same pipeline, but it builds a newly initialised random CNN
# on every run. To protect the files used by app.py, it saves everything into the
# "train_model_outputs" folder and never overwrites rf_model.pkl, pca.pkl, scaler.pkl
# or cnn_feature_model.keras in the main folder.

#Import Libraries
import os
import cv2
import zipfile
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from dotenv import load_dotenv
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)

#Load settings from the .env file
load_dotenv()

#Tongue Image Acquisition - Define Dataset Path
dataset_path = os.getenv(
    "DATASET_PATH",
    os.path.join("Tongue Dataset", "TongeImageDataset", "dataset")
)

#Output folder for the models saved by this script
output_dir = "train_model_outputs"
os.makedirs(output_dir, exist_ok=True)

#Tongue Image Acquisition - Count Images
image_files = os.listdir(dataset_path)
print("Total Images:", len(image_files))

#Feature Extraction - Prepare Multiple Images for CNN
cnn_dataset = []
for file in image_files[:200]:
    path = os.path.join(dataset_path, file)
    img = cv2.imread(path)
    if img is None:
        continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224,224))
    img = img / 255.0
    cnn_dataset.append(img)
cnn_dataset = np.array(cnn_dataset)
print("CNN Dataset Shape:", cnn_dataset.shape)

#Feature Extraction - Building CNN Feature Extractor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input
from tensorflow.keras.layers import Conv2D, MaxPooling2D
feature_model = Sequential([
    Input(shape=(224,224,3)),
    Conv2D(
        32,
        (3,3),
        activation='relu'
    ),
    MaxPooling2D(2,2),
    Conv2D(
        64,
        (3,3),
        activation='relu'
    ),
    MaxPooling2D(2,2)
])
print("CNN Feature Extractor Created Successfully")

#Feature Extraction - Extract CNN Features From Multiple Images
features = feature_model.predict(cnn_dataset)
print("Feature Shape:", features.shape)

#Deep Feature Learning - Flatten CNN Features
deep_features = features.reshape(features.shape[0], -1)
print("Deep Feature Shape:", deep_features.shape)

#CNN Deep Feature Learning - Normalize Deep Features
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
normalized_features = scaler.fit_transform(deep_features)

#PCA - Applying PCA
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
pca_features = pca.fit_transform(normalized_features)
print("PCA Shape:", pca_features.shape)

#K-Means Clustering (pattern groups)
from sklearn.cluster import KMeans
kmeans = KMeans(
    n_clusters=3,
    random_state=42
)
clusters = kmeans.fit_predict(pca_features)
print(clusters)

#Pattern-Group Identification - Split Dataset
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(pca_features,clusters,test_size=0.3,random_state=42,shuffle=True)
print(X_train.shape)
print(X_test.shape)

#Pattern-Group Identification - Train Pattern-Group Classifier
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=30,max_depth=3,min_samples_split=5,min_samples_leaf=3,random_state=42)
model.fit(X_train, y_train)
print("Model Training Completed")

#Save Trained Models (into the output folder, not over the files used by app.py)
import joblib
joblib.dump(model, os.path.join(output_dir, "rf_model.pkl"))
joblib.dump(pca, os.path.join(output_dir, "pca.pkl"))
joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))
feature_model.save(os.path.join(output_dir, "cnn_feature_model.keras"))
print("Models Saved Successfully in:", output_dir)