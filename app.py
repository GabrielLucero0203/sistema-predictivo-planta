import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px

# Configuración general de la página
st.set_page_config(
    page_title="Monitor Predictivo Industrial",
    page_icon="⚙️",
    layout="wide"
)

# Cargar el modelo entrenado en caché para máxima velocidad
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_planta.joblib")

artefacto = cargar_modelo()
modelo = artefacto["modelo"]
columnas_modelo = artefacto["columnas"]

# Encabezado principal
st.title("⚙️ Sistema de Mantenimiento Predictivo Industrial")
st.markdown(
    "Monitoreo inteligente de salud de maquinaria mediante **Machine Learning (Random Forest)** "
    "e ingeniería de variables físicas ($\Delta T$ y Potencia Mecánica)."
)

# Pestañas de operación
tab1, tab2 = st.tabs(["🎛️ Simulador en Tiempo Real", "📂 Análisis por Lotes (CSV)"])

# ==========================================
# PESTAÑA 1: SIMULADOR EN TIEMPO REAL
# ==========================================
with tab1:
    col_izq, col_der = st.columns([1, 1.2])

    with col_izq:
        st.subheader("Lectura de Sensores en Línea")
        temp_aire = st.slider("Temperatura Ambiente [K]", 295.0, 305.0, 300.0, step=0.1)
        temp_proceso = st.slider("Temperatura de Proceso [K]", 305.0, 315.0, 310.0, step=0.1)
        rpm = st.slider("Velocidad Rotacional [rpm]", 1100, 2900, 1500, step=10)
        torque = st.slider("Torque [Nm]", 3.0, 80.0, 40.0, step=0.5)
        desgaste = st.slider("Desgaste de Herramienta [min]", 0, 260, 100, step=5)

    # Cálculo de variables físicas derivadas
    diff_temp = temp_proceso - temp_aire
    potencia = torque * rpm

    entrada = pd.DataFrame([{
        "Air temperature [K]": temp_aire,
        "Process temperature [K]": temp_proceso,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": desgaste,
        "Diff_Temp": diff_temp,
        "Potencia": potencia
    }])[columnas_modelo]

    prob_falla = modelo.predict_proba(entrada)[0][1] * 100
    prediccion = modelo.predict(entrada)[0]

    with col_der:
        st.subheader("Diagnóstico Predictivo")

        # Métricas físicas calculadas
        m1, m2 = st.columns(2)
        m1.metric("Diferencia Térmica (ΔT)", f"{diff_temp:.1f} K")
        m2.metric("Potencia Mecánica", f"{potencia:,.0f} Nm·rpm")

        # Velocímetro interactivo con Plotly
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob_falla,
            number={"suffix": "%", "font": {"size": 42}},
            title={"text": "Probabilidad de Falla Inminente"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#e74c3c" if prob_falla >= 50 else "#2ecc71"},
                "steps": [
                    {"range": [0, 30], "color": "rgba(46, 204, 113, 0.2)"},
                    {"range": [30, 50], "color": "rgba(241, 196, 15, 0.2)"},
                    {"range": [50, 100], "color": "rgba(231, 76, 60, 0.2)"}
                ],
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": 50
                }
            }
        ))
        fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

        if prediccion == 1:
            st.error("🚨 **ALERTA CRÍTICA:** Riesgo alto de falla detectado. Revisar torque, potencia y desgaste.")
        else:
            st.success("✅ **OPERACIÓN NORMAL:** Parámetros dentro de la envolvente segura.")

# ==========================================
# PESTAÑA 2: ANÁLISIS POR LOTES (CSV)
# ==========================================
with tab2:
    st.subheader("Evaluación Masiva de Registros de Turno")
    st.info("Puedes subir el archivo **datos_prueba_turno.csv** incluido en el proyecto para probar el análisis.")

    archivo_subido = st.file_uploader("Cargar archivo CSV de sensores", type=["csv"])

    if archivo_subido is not None:
        df_lote = pd.read_csv(archivo_subido)

        # Ingeniería de variables automática sobre todo el lote
        df_lote["Diff_Temp"] = df_lote["Process temperature [K]"] - df_lote["Air temperature [K]"]
        df_lote["Potencia"] = df_lote["Torque [Nm]"] * df_lote["Rotational speed [rpm]"]

        X_lote = df_lote[columnas_modelo]
        df_lote["Riesgo_Falla_%"] = (modelo.predict_proba(X_lote)[:, 1] * 100).round(1)
        df_lote["Estado"] = df_lote["Riesgo_Falla_%"].apply(
            lambda p: "🚨 ALERTA" if p >= 50 else "✅ NORMAL"
        )

        # KPIs del lote
        total_reg = len(df_lote)
        total_alertas = (df_lote["Estado"] == "🚨 ALERTA").sum()

        k1, k2, k3 = st.columns(3)
        k1.metric("Ciclos Analizados", total_reg)
        k2.metric("Alertas Detectadas", int(total_alertas))
        k3.metric("Tasa de Riesgo del Lote", f"{(total_alertas / total_reg) * 100:.1f}%")

        # Gráfico interactivo Torque vs RPM
        fig_scatter = px.scatter(
            df_lote,
            x="Rotational speed [rpm]",
            y="Torque [Nm]",
            color="Estado",
            size="Riesgo_Falla_%",
            color_discrete_map={"✅ NORMAL": "#2ecc71", "🚨 ALERTA": "#e74c3c"},
            title="Mapa Operativo del Lote: Torque vs Velocidad"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

        # Tabla de resultados y botón de descarga
        st.dataframe(df_lote, use_container_width=True)

        csv_resultado = df_lote.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Descargar Reporte con Predicciones (CSV)",
            data=csv_resultado,
            file_name="reporte_predictivo_turno.csv",
            mime="text/csv"
        )