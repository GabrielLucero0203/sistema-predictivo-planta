import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

print("1. Descargando dataset industrial de sensores...")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
df = pd.read_csv(url)

print("2. Aplicando ingeniería de variables físicas...")
df["Diff_Temp"] = df["Process temperature [K]"] - df["Air temperature [K]"]
df["Potencia"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"]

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
y = df["Machine failure"]

# Dividimos en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("3. Entrenando modelo Random Forest...")
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# Evaluamos rápidamente
predicciones = modelo.predict(X_test)
print("\n--- MÉTRICAS EN VALIDACIÓN ---")
print(classification_report(y_test, predicciones))

# 4. Guardamos el modelo entrenado y la lista de columnas en disco
artefacto = {
    "modelo": modelo,
    "columnas": columnas_sensores
}
joblib.dump(artefacto, "modelo_planta.joblib")
print("✅ Modelo serializado guardado como 'modelo_planta.joblib'")

# 5. Exportamos 50 lecturas de prueba sin etiquetas para testear el dashboard web
muestra_turno = df[[
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]].sample(50, random_state=42)

muestra_turno.to_csv("datos_prueba_turno.csv", index=False)
print("✅ Archivo de muestra generado: 'datos_prueba_turno.csv'")