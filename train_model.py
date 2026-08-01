import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Ensure Dataset Exists (Auto-generate if missing)
DATASET_PATH = 'grain_spoilage_dataset.csv'

if not os.path.exists(DATASET_PATH):
    print("📄 Creating 'grain_spoilage_dataset.csv'...")
    csv_data = """temp,humidity,gas_adc,label
21.5,45.2,420,0
22.1,48.0,450,0
20.8,42.5,380,0
23.0,50.1,510,0
19.5,44.0,350,0
21.0,46.8,400,0
22.8,52.4,550,0
20.2,41.1,360,0
24.1,55.0,620,0
23.5,53.2,590,0
21.9,47.5,430,0
22.4,49.2,480,0
20.5,43.8,390,0
23.8,54.1,600,0
21.2,46.0,410,0
26.5,62.0,1250,1
27.1,65.4,1380,1
28.0,68.2,1500,1
25.8,61.5,1180,1
27.5,66.0,1420,1
26.0,72.1,980,1
28.4,70.5,1600,1
25.2,74.0,1050,1
27.8,64.8,1400,1
26.9,67.3,1310,1
28.8,69.0,1720,1
27.2,63.5,1290,1
26.2,71.0,1100,1
28.1,66.8,1550,1
27.0,64.0,1350,1
32.5,78.4,2450,2
34.0,82.1,2800,2
31.8,80.0,2300,2
35.2,85.5,3100,2
33.1,79.2,2600,2
30.9,83.0,2250,2
36.0,88.0,3450,2
32.0,76.8,2380,2
34.5,84.0,2950,2
33.8,81.5,2720,2
31.2,79.0,2210,2
35.8,86.2,3300,2
32.8,80.5,2510,2
34.1,83.8,2890,2
33.5,77.9,2640,2"""
    with open(DATASET_PATH, 'w') as f:
        f.write(csv_data)
    print("Dataset generated successfully!\n")

# 2. Load Dataset & Separate Features and Target Labels
df = pd.read_csv(DATASET_PATH)
print("--- Dataset Sample ---")
print(df.head(), "\n")

X = df[['temp', 'humidity', 'gas_adc']]
y = df['label']  # 0 = Safe, 1 = Warning, 2 = Spoilage

# 3. Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize & Train Random Forest Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Evaluate Accuracy
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"✅ Model Training Complete!")
print(f"🎯 Model Accuracy: {accuracy * 100:.2f}%\n")

# 5. Save Model File (.pkl)
MODEL_FILENAME = 'agri_mycosense_model.pkl'
joblib.dump(model, MODEL_FILENAME)
print(f"💾 Trained model saved as '{MODEL_FILENAME}'\n")

# 6. Test Live Inference on Sample ESP32 Readings
print("--- Testing Live ESP32 Sensor Predictions ---")

sample_inputs = [
    [21.8, 46.5, 410],   # Normal / Safe conditions
    [27.4, 66.2, 1410],  # Elevated risk / Warning
    [33.5, 81.0, 2650]   # Severe off-gassing / Spoilage
]

status_map = {0: "🟢 Safe", 1: "🟡 Warning", 2: "🔴 Spoilage Detected"}

for idx, sample in enumerate(sample_inputs, 1):
    pred_class = model.predict([sample])[0]
    probabilities = model.predict_proba([sample])[0]
    risk_score = max(probabilities) * 100
    
    print(f"Sample #{idx} -> Temp: {sample[0]}°C, Humidity: {sample[1]}%, Gas ADC: {sample[2]}")
    print(f"   Predicted Status: {status_map[pred_class]}")
    print(f"   Calculated Confidence/Risk Level: {risk_score:.1f}%\n")