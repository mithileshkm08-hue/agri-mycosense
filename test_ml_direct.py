import joblib

# 1. Load your saved Random Forest model
model = joblib.load('agri_mycosense_model.pkl')

# 2. Define your test sensor inputs: [Temperature (°C), Humidity (%), Gas ADC]
# You can change these numbers to test any scenario!
test_inputs = [
    [21.5, 45.0, 410],   # Normal conditions
    [27.4, 66.0, 1400],  # Warning conditions
    [33.5, 78.0, 2650]   # Spoilage conditions
]

status_map = {
    0: "🟢 SAFE",
    1: "🟡 WARNING",
    2: "🔴 SPOILAGE DETECTED"
}

print("\n--- DIRECT RANDOM FOREST ML MODEL OUTPUTS ---")

for i, sample in enumerate(test_inputs, 1):
    temp, hum, gas = sample
    
    # Pass inputs directly into the Random Forest model
    predicted_class = model.predict([sample])[0]             # Predicts class: 0, 1, or 2
    probabilities = model.predict_proba([sample])[0]         # Calculates probability array
    
    # Calculate risk confidence percentage
    risk_score = round(float(max(probabilities) * 100), 1)
    
    print(f"\nSample #{i} Inputs -> Temp: {temp}°C | Humidity: {hum}% | Gas ADC: {gas}")
    print(f"  🤖 Predicted Status : {status_map[predicted_class]}")
    print(f"  📊 Calculated Risk   : {risk_score}%")

print("\n--------------------------------------------")