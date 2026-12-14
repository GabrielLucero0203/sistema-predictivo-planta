# ⚙️ Sistema de Mantenimiento Predictivo Industrial (End-to-End)

Aplicación web interactiva desarrollada en **Python** con **Streamlit**, **Scikit-Learn** y **Plotly** para el monitoreo en tiempo real y análisis por lotes de maquinaria industrial.

## 🚀 Funcionalidades Principales

- **Simulador en Tiempo Real:** Control interactivo de variables de proceso (Temperatura ambiente/proceso, RPM, Torque y Desgaste de herramienta) con cálculo automático de **Diferencia Térmica ($\Delta T$)** y **Potencia Mecánica**, mostrando el riesgo de falla en un velocímetro digital (`Plotly`).
- **Análisis Masivo por Lotes (CSV):** Ingesta de registros de turno, evaluación automatizada con modelo serializado (`Random Forest`), visualización de zonas críticas y exportación de reportes filtrados.

## 🛠️ Stack Tecnológico

- **Lenguaje:** Python 3
- **Machine Learning:** Scikit-Learn (`RandomForestClassifier`), Joblib
- **Procesamiento de Datos:** Pandas, NumPy
- **Interfaz y Visualización:** Streamlit, Plotly

## 💻 Ejecución Local

```bash
pip install -r requirements.txt
python entrenar_modelo.py
python -m streamlit run app.py