import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

print("1. Descargando dataset industrial...")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
df = pd.read_csv(url)

print("2. Ingeniería de variables físicas...")
df["Diff_Temp"] = df["Process temperature [K]"] - df["Air temperature [K]"]
df["Potencia"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"]

# Etiqueta multiclase según el modo de falla real
condiciones = [
    df["TWF"] == 1,
    df["HDF"] == 1,
    df["PWF"] == 1,
    df["OSF"] == 1,
    df["Machine failure"] == 1
]
clases = [
    "Desgaste de Herramienta (TWF)",
    "Falla Disipación Térmica (HDF)",
    "Falla de Potencia (PWF)",
    "Falla por Sobreesfuerzo (OSF)",
    "Falla Aleatoria / Otra (RNF)"
]
df["Diagnostico"] = np.select(condiciones, clases, default="Operación Normal")

columnas_sensores = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Diff_Temp",
    "Potencia"
]

X = df[columnas_sensores]
y = df["Diagnostico"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("3. Entrenando modelo multiclase...")
modelo = RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42)
modelo.fit(X_train, y_train)

print("\n--- REPORTE MULTICLASE ---")
print(classification_report(y_test, modelo.predict(X_test), zero_division=0))

artefacto = {
    "modelo": modelo,
    "columnas": columnas_sensores
}
joblib.dump(artefacto, "modelo_planta.joblib")
print("✅ 'modelo_planta.joblib' actualizado con diagnóstico de causa raíz.")