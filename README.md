## Project overview

The framework has five stages: image acquisition and preprocessing, tongue segmentation, feature extraction, pattern analysis, and a digital twin that tracks change over time.

<img width="1589" height="390" alt="image" src="https://github.com/user-attachments/assets/488adf43-638e-482d-b149-72c2bc59a871" />


## 1. Image acquisition and preprocessing

Tongue images are resized to 224 × 224, converted to RGB and normalised to the range 0 to 1.

<img width="512" height="409" alt="image" src="https://github.com/user-attachments/assets/bab59f8a-9a69-447f-9337-ea7259ab7cb6" />


## 2. Tongue segmentation

The tongue is segmented with grayscale conversion, Gaussian blur, inverse thresholding and the largest contour. The mask is applied to the image and the tongue region is cropped.

<img width="389" height="409" alt="image" src="https://github.com/user-attachments/assets/aa362b41-9f16-4b5d-a0f1-c3ae8d97d693" />

<img width="389" height="409" alt="image" src="https://github.com/user-attachments/assets/20225f91-6150-47c1-9d3f-2808576c49f7" />

<img width="389" height="409" alt="image" src="https://github.com/user-attachments/assets/028080cc-620a-41bc-90d8-faa6730766cc" />

<img width="389" height="409" alt="image" src="https://github.com/user-attachments/assets/cf61a357-ec66-4ab2-8516-b207d801d1f7" />

<img width="389" height="409" alt="image" src="https://github.com/user-attachments/assets/e658d98f-a377-479b-a39e-a5aec8b35333" />

<img width="389" height="409" alt="image" src="https://github.com/user-attachments/assets/5bdfbd17-f2ab-4b9a-9967-1f922567ca07" />

<img width="389" height="409" alt="image" src="https://github.com/user-attachments/assets/6be15f29-36af-4561-b31e-b4f89e33f8a1" />


The generated mask is compared with the ground-truth mask using IoU and Dice.

<img width="512" height="409" alt="image" src="https://github.com/user-attachments/assets/14eb395a-f63b-4d44-a5c8-cdcb9f7de94b" />
<img width="389" height="409" alt="image" src="https://github.com/user-attachments/assets/97e1f367-a34a-4fa5-b921-549b3906bedc" />


| Metric | Mean | Std |
|---|---|---|
| IoU | 0.27343489407538296 | 0.06687436922246581 |
| Dice | 0.4254799601602728 | 0.07620411596732118 |


## 3. Feature extraction

Colour channels, edges, texture and intensity histogram are extracted from the segmented tongue.

<img width="950" height="313" alt="image" src="https://github.com/user-attachments/assets/0582a092-40dc-4827-93fd-ef9b69018d25" />

<img width="389" height="409" alt="image" src="https://github.com/user-attachments/assets/91f8877c-2c6d-4dd7-9dac-5c22d3a66228" />

<img width="580" height="453" alt="image" src="https://github.com/user-attachments/assets/9cf426d5-448f-434e-8408-21981ff6b01f" />

A CNN with two Conv2D and MaxPooling blocks (32 and 64 filters) produces the deep features. The features are flattened, scaled with `StandardScaler` and reduced with PCA to 2 components.

<img width="948" height="944" alt="image" src="https://github.com/user-attachments/assets/92490b02-fbdc-4cf2-99d2-1f2362946359" />

<img width="707" height="545" alt="image" src="https://github.com/user-attachments/assets/8c4321f4-2e28-43bf-810a-760bbfce92bc" />

<img width="790" height="590" alt="image" src="https://github.com/user-attachments/assets/b594a063-08a3-4160-81d8-8c01b765b0e9" />


## 4. Pattern analysis

K-Means groups the PCA features into 3 clusters (Low, Moderate and High risk pattern groups). A Random Forest is trained to predict the group.

<img width="707" height="545" alt="image" src="https://github.com/user-attachments/assets/6b39532a-75f7-4194-a12e-9cab196d2e25" />

<img width="505" height="468" alt="image" src="https://github.com/user-attachments/assets/da265b43-a2bd-4f24-b43a-a46ab04b266a" />

<img width="536" height="545" alt="image" src="https://github.com/user-attachments/assets/8b39ffd1-e4ca-49d5-9908-e7ed7276b281" />

<img width="536" height="391" alt="image" src="https://github.com/user-attachments/assets/13dfe3c1-dd3d-44d8-8020-5d39a4994cf4" />

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Logistic Regression | 0.9833 | 0.9839 | 0.9833 | 0.9830 |
| Decision Tree | 0.9667  | 0.9674  | 0.9667  | 0.96674 |
| SVM | 0.9833 | 0.9839 | 0.9833 | 0.9830 |
| KNN | 0.9833 | 0.9839 | 0.9833 | 0.9830 |
| Random Forest | 0.9864 | 0.9852 | 0.9864 | 0.9860 |

Anomaly detection uses the distance of each sample from the mean feature vector. Samples above the mean plus one standard deviation are marked as anomalous.

<img width="989" height="590" alt="image" src="https://github.com/user-attachments/assets/c0e602ef-3e13-4382-b0af-f99b45447d53" />


## 5. Digital twin

Each patient has a twin record in MySQL that holds the profile, CNN features, PCA features, cluster, anomaly status and prediction. The previous and current states are compared (redness, texture, cracks, cluster shift, anomaly score and PCA drift) to give a progression pattern: Low, Moderate or High.

## Important limitations

- The CNN feature extractor is **not trained**. It uses random weights, so it must be saved once (`cnn_feature_model.keras`, notebook Cell 42) and reused.
- The Low, Moderate and High labels come from **unsupervised K-Means clusters**, not from clinical diabetes labels. Classifier scores show how well the model reproduces these clusters, not how well it detects diabetes.
- The digital twin comparison values in the demo cells are illustrative.
- No clinical validation has been done.

## Repository structure

```
.
├── Diabetes Detection Model.ipynb   # Reference pipeline
├── Train_model.py                   # Script version (new random CNN on each run)
├── app.py                           # Application that loads the saved models
├── pca.pkl
├── rf_model.pkl
├── scaler.pkl
└── .env.example
```

The dataset, `archive.zip`, `cnn_feature_model.keras` and `.env` are not included.

## Setup

```bash
pip install tensorflow opencv-python matplotlib scikit-learn seaborn pandas joblib python-dotenv mysql-connector-python
```

1. Download the tongue image dataset from its original source (`<add link>`) and place `archive.zip` in the project folder.
2. Copy `.env.example` to `.env` and add your own values:

```
ZIP_PATH=archive.zip
EXTRACT_PATH=Tongue Dataset
DATASET_PATH=Tongue Dataset/TongeImageDataset/dataset
DB_HOST=localhost
DB_USER=root
DB_PASSWORD=your_password_here
DB_NAME=DigitalTwinDB
```

3. Start MySQL. The notebook creates the `DigitalTwinDB` database and the `PatientTwin` table.
4. Open the project folder, run `Diabetes Detection Model.ipynb` from the top, then start the application with `python app.py`.

## Privacy

Do not upload real patient data. The names and IDs in the notebook (`Rahul`, `P001`) are demo values.

## License

MIT License.
