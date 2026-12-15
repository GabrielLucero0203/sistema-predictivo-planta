import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
import plotly.express as px

# 1. Configuración general de página
st.set_page_config(
    page_title="Predictive Maintenance HMI | Planta Industrial",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Ajuste fino de márgenes superiores con CSS
st.markdown("""
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
        div[data-testid="stMetricValue"] { font-size: 1.8rem; }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_planta.joblib")

artefacto = cargar_modelo()
modelo = artefacto["modelo"]
columnas_modelo = artefacto["columnas"]

# ==========================================
# BARRA LATERAL: PANEL DE CONTROL DE SENSORES
# ==========================================
with st.sidebar:
    st.header("🎛️ Panel de Telemetría")
    st.caption("Ajuste los parámetros operativos de la unidad:")
    
    st.subheader("Térmica")
    temp_aire = st.slider("Temp. Ambiente [K]", 295.0, 305.0, 300.0, step=0.1)
    temp_proceso = st.slider("Temp. Proceso [K]", 305.0, 315.0, 310.0, step=0.1)
    
    st.subheader("Mecánica")
    rpm = st.slider("Velocidad [rpm]", 1100, 2900, 1500, step=10)
    torque = st.slider("Torque [Nm]", 3.0, 80.0, 40.0, step=0.5)
    desgaste = st.slider("Desgaste Herramienta [min]", 0, 260, 100, step=5)
    
    st.divider()
    st.caption("Modelo: Random Forest Classifier\nAutor: Gabriel Lucero")

# ==========================================
# ENCABEZADO PRINCIPAL
# ==========================================
st.title("⚙️ Monitor Predictivo de Salud de Maquinaria")
st.caption("Sistema de diagnóstico en tiempo real y auditoría por lotes • Arquitectura ML Industrial")

tab1, tab2 = st.tabs(["📊 Monitoreo en Tiempo Real (HMI)", "📂 Auditoría por Lotes (CSV)"])

# ==========================================
# PESTAÑA 1: MONITOREO EN TIEMPO REAL
# ==========================================
with tab1:
    # Cálculo de variables físicas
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

    # Fila superior: 4 Tarjetas KPI delimitadas
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        with st.container(border=True):
            st.metric("Diferencia Térmica (ΔT)", f"{diff_temp:.1f} K", delta=f"{diff_temp - 10:.1f} K vs nominal", delta_color="inverse")
    with k2:
        with st.container(border=True):
            st.metric("Potencia Mecánica", f"{potencia:,.0f} Nm·rpm")
    with k3:
        with st.container(border=True):
            st.metric("Desgaste Acumulado", f"{desgaste} min", delta=f"{240 - desgaste} min restantes")
    with k4:
        with st.container(border=True):
            estado_texto = "CRÍTICO" if prediccion == 1 else "ÓPTIMO"
            st.metric("Estado de Unidad", estado_texto, delta=f"{prob_falla:.1f}% riesgo", delta_color="inverse")

    # Fila central: Velocímetro + Perfil de Carga Normalizado
    col_izq, col_der = st.columns([1.1, 1])

    with col_izq:
        with st.container(border=True):
            st.subheader("Índice de Riesgo de Falla")
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob_falla,
                number={"suffix": "%", "font": {"size": 44, "color": "#F0F6FC"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#8B949E"},
                    "bar": {"color": "#EF4444" if prob_falla >= 50 else "#00B4D8", "thickness": 0.28},
                    "bgcolor": "#0E1117",
                    "borderwidth": 1,
                    "bordercolor": "#30363D",
                    "steps": [
                        {"range": [0, 30], "color": "rgba(16, 185, 129, 0.18)"},
                        {"range": [30, 50], "color": "rgba(245, 158, 11, 0.18)"},
                        {"range": [50, 100], "color": "rgba(239, 68, 68, 0.22)"}
                    ],
                    "threshold": {
                        "line": {"color": "#EF4444", "width": 3},
                        "thickness": 0.8,
                        "value": 50
                    }
                }
            ))
            fig_gauge.update_layout(
                height=290,
                margin=dict(l=25, r=25, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)"
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            if prediccion == 1:
                st.error("🚨 **INTERVENCIÓN REQUERIDA:** Probabilidad de falla superior al umbral operativo (50%).")
            else:
                st.success("✅ **OPERACIÓN ESTABLE:** Todos los parámetros operan dentro de la envolvente segura.")

    with col_der:
        with st.container(border=True):
            st.subheader("Nivel de Exigencia por Variable (%)")
            # Normalización respecto a límites operativos máximos del equipo
            df_carga = pd.DataFrame({
                "Variable": ["Desgaste Herramienta", "Torque Aplicado", "Velocidad (RPM)", "Gradiente Térmico"],
                "Porcentaje": [
                    min((desgaste / 250) * 100, 100),
                    min((torque / 77) * 100, 100),
                    min(((rpm - 1100) / 1800) * 100, 100),
                    min((diff_temp / 13) * 100, 100)
                ]
            })
            fig_bar = px.bar(
                df_carga,
                x="Porcentaje",
                y="Variable",
                orientation="h",
                text=df_carga["Porcentaje"].apply(lambda x: f"{x:.0f}%"),
                color="Porcentaje",
                color_continuous_scale=["#00B4D8", "#F59E0B", "#EF4444"],
                range_color=[0, 100]
            )
            fig_bar.update_layout(
                height=348,
                margin=dict(l=10, r=20, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                coloraxis_showscale=False,
                xaxis=dict(range=[0, 108], showgrid=True, gridcolor="#21262D", title="Capacidad Utilizada (%)"),
                yaxis=dict(title="")
            )
            fig_bar.update_traces(textposition="outside")
            st.plotly_chart(fig_bar, use_container_width=True)

# ==========================================
# PESTAÑA 2: AUDITORÍA POR LOTES (CSV)
# ==========================================
with tab2:
    with st.container(border=True):
        st.subheader("Cargar Registro de Turno")
        archivo_subido = st.file_uploader(
            "Arrastre un archivo CSV de sensores (ej. datos_prueba_turno.csv)",
            type=["csv"]
        )

    if archivo_subido is not None:
        df_lote = pd.read_csv(archivo_subido)
        df_lote["Diff_Temp"] = df_lote["Process temperature [K]"] - df_lote["Air temperature [K]"]
        df_lote["Potencia"] = df_lote["Torque [Nm]"] * df_lote["Rotational speed [rpm]"]

        X_lote = df_lote[columnas_modelo]
        df_lote["Riesgo_Falla_%"] = (modelo.predict_proba(X_lote)[:, 1] * 100).round(1)
        df_lote["Estado"] = df_lote["Riesgo_Falla_%"].apply(
            lambda p: "🚨 ALERTA" if p >= 50 else "✅ NORMAL"
        )

        total_reg = len(df_lote)
        total_alertas = int((df_lote["Estado"] == "🚨 ALERTA").sum())

        c1, c2, c3 = st.columns(3)
        with c1:
            with st.container(border=True):
                st.metric("Ciclos Auditados", total_reg)
        with c2:
            with st.container(border=True):
                st.metric("Alertas Críticas", total_alertas)
        with c3:
            with st.container(border=True):
                st.metric("Índice de Riesgo del Turno", f"{(total_alertas / total_reg) * 100:.1f}%")

        with st.container(border=True):
            fig_scatter = px.scatter(
                df_lote,
                x="Rotational speed [rpm]",
                y="Torque [Nm]",
                color="Estado",
                size="Riesgo_Falla_%",
                color_discrete_map={"✅ NORMAL": "#00B4D8", "🚨 ALERTA": "#EF4444"},
                title="Envolvente Operativa: Torque vs. Velocidad Rotacional"
            )
            fig_scatter.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(gridcolor="#21262D"),
                yaxis=dict(gridcolor="#21262D")
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        with st.container(border=True):
            st.subheader("Detalle de Lecturas Evaluadas")
            st.dataframe(df_lote, use_container_width=True)
            csv_resultado = df_lote.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Exportar Reporte de Auditoría (CSV)",
                data=csv_resultado,
                file_name="reporte_predictivo_turno.csv",
                mime="text/csv"
            )