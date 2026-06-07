"""
Rebuild Random Forest model dari baru.csv dan simpan ulang pkl
yang kompatibel dengan versi sklearn saat ini.
"""
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("baru.csv")

# Kolom yang dipakai sebagai fitur
FEATURE_COLS = [
    "Age_Category", "Gender", "Sleep_Duration", "Physical_Activity",
    "Screen_Time", "Alcohol_Intake", "Smoking_Habit", "Work_Hours",
    "Social_Interactions", "Meditation_Practice"
]
TARGET = "Stress_Detection"

# Encode kolom kategorikal
CATEGORICAL = ["Age_Category", "Gender", "Smoking_Habit", "Meditation_Practice"]

encoders = {}
df_enc = df.copy()
for col in CATEGORICAL:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df_enc[FEATURE_COLS].values
y = df_enc[TARGET].values

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    class_weight="balanced"
)
model.fit(X, y)

# Simpan ulang pkl
with open("rf_stress_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)

with open("features.pkl", "wb") as f:
    pickle.dump(FEATURE_COLS, f)

# Verifikasi
preds = model.predict(X)
acc = (preds == y).mean()
print(f"[OK] Model rebuilt with sklearn {__import__('sklearn').__version__}")
print(f"[OK] Training accuracy: {acc*100:.1f}%")
print(f"[OK] Classes: {model.classes_}")
print(f"[OK] Features: {FEATURE_COLS}")
print(f"[OK] Encoder keys: {list(encoders.keys())}")
