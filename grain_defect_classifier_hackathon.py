import cv2
import numpy as np
import pandas as pd
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

print("🌾 --- Agri-MycoSense: Multi-Model Morphological & Grain Defect Classifier ---\n")

DATASET_FILE = 'grain_morphology_dataset.csv'

def generate_hackathon_dataset():
    print("⚡ Generating synthetic morphological dataset for benchmark...")
    np.random.seed(42)
    data = []
    
    # 0 = Grade 1 Healthy | 1 = Broken | 2 = Shriveled | 3 = Foreign Matter
    for _ in range(120):
        data.append([np.random.normal(1200, 80), np.random.normal(140, 10), np.random.normal(1.8, 0.15), np.random.normal(0.6, 0.05), np.random.uniform(0.92, 0.99), np.random.normal(22, 2), np.random.normal(180, 15), np.random.normal(200, 15), 0])
    for _ in range(90):
        data.append([np.random.normal(650, 120), np.random.normal(100, 15), np.random.normal(1.3, 0.3), np.random.normal(0.4, 0.1), np.random.uniform(0.70, 0.88), np.random.normal(22, 3), np.random.normal(175, 20), np.random.normal(190, 20), 1])
    for _ in range(80):
        data.append([np.random.normal(450, 60), np.random.normal(90, 8), np.random.normal(2.4, 0.3), np.random.normal(0.8, 0.05), np.random.uniform(0.85, 0.94), np.random.normal(18, 4), np.random.normal(140, 25), np.random.normal(150, 25), 2])
    for _ in range(60):
        data.append([np.random.normal(300, 150), np.random.normal(80, 30), np.random.normal(1.1, 0.4), np.random.normal(0.3, 0.2), np.random.uniform(0.50, 0.80), np.random.choice([50, 5]), np.random.normal(80, 30), np.random.normal(80, 30), 3])

    df = pd.DataFrame(data, columns=['area', 'perimeter', 'aspect_ratio', 'eccentricity', 'solidity', 'hue', 'saturation', 'value', 'label'])
    df.to_csv(DATASET_FILE, index=False)
    print(f"✅ Training dataset ready: '{DATASET_FILE}'\n")

if not os.path.exists(DATASET_FILE):
    generate_hackathon_dataset()

df = pd.read_csv(DATASET_FILE)
X = df[['area', 'perimeter', 'aspect_ratio', 'eccentricity', 'solidity', 'hue', 'saturation', 'value']]
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Candidate Models
models = {
    "Random Forest": RandomForestClassifier(n_estimators=50, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=50, random_state=42),
    "Support Vector Machine (SVM)": SVC(probability=True, random_state=42),
    "Neural Network (MLP)": MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500, random_state=42),
    "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5)
}

if HAS_XGBOOST:
    models["XGBoost Classifier"] = XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42)

print("==================================================")
print("📊 HACKATHON ML MODEL BENCHMARK COMPARISON")
print("==================================================")

trained_models = {}
accuracies = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test)) * 100
    trained_models[name] = model
    accuracies[name] = acc
    print(f"🤖 {name:<30} | Accuracy: {acc:.2f}%")

best_model_name = max(accuracies, key=accuracies.get)
best_clf = trained_models[best_model_name]

print("--------------------------------------------------")
print(f"🏆 WINNING MODEL: {best_model_name} ({accuracies[best_model_name]:.2f}% Accuracy)")
print("==================================================\n")

CLASS_NAMES = {0: "Grade 1 Healthy", 1: "Broken Kernel", 2: "Shriveled Kernel", 3: "Foreign Matter"}

sample_batch = [
    [1250, 142, 1.82, 0.62, 0.96, 22.1, 182, 205], # Healthy
    [620,  105, 1.25, 0.42, 0.74, 22.0, 175, 190], # Broken
    [440,  88,  2.35, 0.81, 0.89, 18.2, 142, 155], # Shriveled
    [250,  70,  1.10, 0.35, 0.65, 52.0, 85,  75],   # Foreign Matter
]

results = []
areas = []

print(f"--- Live Inspection using {best_model_name} ---\n")
for idx, sample in enumerate(sample_batch, 1):
    pred = best_clf.predict([sample])[0]
    prob = max(best_clf.predict_proba([sample])[0]) * 100
    results.append(pred)
    areas.append(sample[0])
    print(f"Kernel #{idx} -> Area: {sample[0]}px | Solidity: {sample[4]}")
    print(f"   Classification: {CLASS_NAMES[pred]} (Confidence: {prob:.1f}%)\n")

# Commercial Grade Calculation
total = len(results)
healthy_pct = (results.count(0) / total) * 100
broken_pct = (results.count(1) / total) * 100
shriveled_pct = (results.count(2) / total) * 100
foreign_pct = (results.count(3) / total) * 100

spoilage_defect_ratio = ((total - results.count(0)) / total) * 100
uniformity = max(0.0, 1.0 - (np.std(areas) / np.mean(areas))) * 100

print("==================================================")
print("🏅 COMMERCIAL GRAIN BATCH GRADING REPORT")
print("==================================================")
print(f"Healthy Kernel Ratio    : {healthy_pct:.1f}%")
print(f"Broken Kernel Ratio     : {broken_pct:.1f}%")
print(f"Shriveled Kernel Ratio  : {shriveled_pct:.1f}%")
print(f"Foreign Matter Ratio    : {foreign_pct:.1f}%")
print(f"--------------------------------------------------")
print(f"⚠️ TOTAL SPOILAGE / DEFECT RATIO: {spoilage_defect_ratio:.1f}%")
print(f"Uniformity Index (UI)   : {uniformity:.1f}%")

if spoilage_defect_ratio < 5.0 and uniformity > 75.0:
    print("Spoilage Risk Level     : 🟢 MINIMAL RISK")
    print("Commercial Rating       : GRADE 1 PREMIUM SEED QUALITY")
elif spoilage_defect_ratio < 15.0:
    print("Spoilage Risk Level     : 🟡 MODERATE DEFECT RISK")
    print("Commercial Rating       : GRADE 2 STANDARD MILLING QUALITY")
else:
    print("Spoilage Risk Level     : 🔴 HIGH SPOILAGE RISK")
    print("Commercial Rating       : GRADE 3 DISCOUNTED / FEED GRADE")
print("==================================================")