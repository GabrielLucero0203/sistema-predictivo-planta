import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px
from fpdf import FPDF
from datetime import datetime

st.set_page_config(
    page_title="Predictive Maintenance HMI v2.0",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
        div[data-testid="stMetricValue"] { font-size: 1.7rem; }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_planta.joblib")

artefacto = cargar_modelo()
modelo = artefacto["modelo"]
columnas_modelo = artefacto["columnas"]
clases_modelo = list(modelo.classes_)
idx_normal = clases_modelo.index("Operación Normal")

ACCIONES_CORRECTIVAS = {
    "Operación Normal": "Continuar operación estándar. Próxima inspección según cronograma.",
    "Desgaste de Herramienta (TWF)": "Programar recambio inmediato de inserto/herramienta de corte.",
    "Falla Disipación Térmica (HDF)": "Verificar flujo de refrigerante, intercambiador térmico y ventilación.",
    "Falla de Potencia (PWF)": "Revisar variador de frecuencia (VFD), alimentación eléctrica y relación Torque/RPM.",
    "Falla por Sobreesfuerzo (OSF)": "Reducir carga mecánica / avance de corte y verificar desgaste acumulado.",
    "Falla Aleatoria / Otra (RNF)": "Realizar inspección preventiva general de sensores y anclajes."
}

def generar_pdf_reporte(df_eval, total_reg, total_alertas):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "REPORTE DE AUDITORIA PREDICTIVA - PLANTA INDUSTRIAL", ln=True)
    
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 7, f"Fecha de emision: {datetime.now().strftime('%d/%m/%Y %H:%M')} | Autor: Gabriel Lucero", ln=True)
    pdf.ln(4)
    
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Resumen Ejecutivo del Turno", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, f"- Ciclos totales evaluados: {total_reg}", ln=True)
    pdf.cell(0, 7, f"- Alertas criticas detectadas: {total_alertas} ({(total_alertas/total_reg)*100:.1f}%)", ln=True)
    pdf.ln(5)
    
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "2. Ordenes de Trabajo / Unidades en Riesgo", ln=True)
    pdf.set_font("Helvetica", "", 9)
    
    criticos = df_eval[df_eval["Diagnostico"] != "Operación Normal"]
    if criticos.empty:
        pdf.cell(0, 7, "Sin anomalias detectadas durante el turno.", ln=True)
    else:
        for idx, row in criticos.iterrows():
            linea = (
                f"Ciclo #{idx} | {row['Diagnostico']} ({row['Riesgo_Falla_%']}%) | "
                f"RPM: {row['Rotational speed [rpm]']} | Torque: {row['Torque [Nm]']} Nm | "
                f"Desgaste: {row['Tool wear [min]']} min"
            )
            pdf.cell(0, 6, linea.encode("latin-1", "replace").decode("latin-1"), ln=True)
            
    return bytes(pdf.output())

# ==========================================
# BARRA LATERAL
# ==========================================
with st.sidebar:
    st.header("🎛️ Panel de Telemetría")
    st.caption("Parámetros de sensores en línea:")
    
    st.subheader("Térmica")
    temp_aire = st.slider("Temp. Ambiente [K]", 295.0, 305.0, 300.0, step=0.1)
    temp_proceso = st.slider("Temp. Proceso [K]", 305.0, 315.0, 310.0, step=0.1)
    
    st.subheader("Mecánica")
    rpm = st.slider("Velocidad [rpm]", 1100, 2900, 1500, step=10)
    torque = st.slider("Torque [Nm]", 3.0, 80.0, 40.0, step=0.5)
    desgaste = st.slider("Desgaste Herramienta [min]", 0, 260, 100, step=5)
    
    st.divider()
    st.caption("Versión 2.0 • Diagnóstico Multiclase + PDF\nAutor: Gabriel Lucero")

# ==========================================
# ENCABEZADO
# ==========================================
st.title("⚙️ Monitor Predictivo Industrial v2.0")
st.caption("Diagnóstico multiclase de causa raíz y emisión automática de órdenes de trabajo")

tab1, tab2 = st.tabs(["📊 Monitoreo en Tiempo Real (HMI)", "📂 Auditoría y Reporte PDF (CSV)"])

# ==========================================
# PESTAÑA 1: MONITOREO EN TIEMPO REAL
# ==========================================
with tab1:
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

    probs = modelo.predict_proba(entrada)[0]
    prob_falla = (1.0 - probs[idx_normal]) * 100
    
    if prob_falla >= 50:
        probs_fallas = probs.copy()
        probs_fallas[idx_normal] = -1
        diagnostico = clases_modelo[int(np.argmax(probs_fallas))]
    else:
        diagnostico = "Operación Normal"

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
            estado_texto = "FALLA DETECTADA" if diagnostico != "Operación Normal" else "ÓPTIMO"
            st.metric("Estado Operativo", estado_texto, delta=f"{prob_falla:.1f}% riesgo", delta_color="inverse")

    col_izq, col_der = st.columns([1.1, 1])

    with col_izq:
        with st.container(border=True):
            st.subheader("Índice de Riesgo y Diagnóstico")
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
                    "threshold": {"line": {"color": "#EF4444", "width": 3}, "thickness": 0.8, "value": 50}
                }
            ))
            fig_gauge.update_layout(height=265, margin=dict(l=25, r=25, t=15, b=5), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_gauge, use_container_width=True)

            if diagnostico != "Operación Normal":
                st.error(f"🚨 **CAUSA DETECTADA: {diagnostico}**\n\n🔧 **Acción:** {ACCIONES_CORRECTIVAS[diagnostico]}")
            else:
                st.success(f"✅ **{diagnostico}**\n\n🔧 {ACCIONES_CORRECTIVAS[diagnostico]}")

    with col_der:
        with st.container(border=True):
            st.subheader("Nivel de Exigencia por Variable (%)")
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
                df_carga, x="Porcentaje", y="Variable", orientation="h",
                text=df_carga["Porcentaje"].apply(lambda x: f"{x:.0f}%"),
                color="Porcentaje", color_continuous_scale=["#00B4D8", "#F59E0B", "#EF4444"], range_color=[0, 100]
            )
            fig_bar.update_layout(
                height=348, margin=dict(l=10, r=20, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False,
                xaxis=dict(range=[0, 108], showgrid=True, gridcolor="#21262D", title="Capacidad Utilizada (%)"),
                yaxis=dict(title="")
            )
            fig_bar.update_traces(textposition="outside")
            st.plotly_chart(fig_bar, use_container_width=True)

# ==========================================
# PESTAÑA 2: AUDITORÍA Y REPORTE PDF
# ==========================================
with tab2:
    with st.container(border=True):
        st.subheader("Cargar Registro de Turno")
        archivo_subido = st.file_uploader("Arrastre un archivo CSV de sensores (ej. datos_prueba_turno.csv)", type=["csv"])

    if archivo_subido is not None:
        df_lote = pd.read_csv(archivo_subido)
        df_lote["Diff_Temp"] = df_lote["Process temperature [K]"] - df_lote["Air temperature [K]"]
        df_lote["Potencia"] = df_lote["Torque [Nm]"] * df_lote["Rotational speed [rpm]"]

        X_lote = df_lote[columnas_modelo]
        probs_lote = modelo.predict_proba(X_lote)
        riesgo_lote = (1.0 - probs_lote[:, idx_normal]) * 100
        df_lote["Riesgo_Falla_%"] = riesgo_lote.round(1)

        diagnosticos_lote = []
        for i, r in enumerate(riesgo_lote):
            if r >= 50:
                fila_p = probs_lote[i].copy()
                fila_p[idx_normal] = -1
                diagnosticos_lote.append(clases_modelo[int(np.argmax(fila_p))])
            else:
                diagnosticos_lote.append("Operación Normal")
        df_lote["Diagnostico"] = diagnosticos_lote

        total_reg = len(df_lote)
        total_alertas = int((df_lote["Diagnostico"] != "Operación Normal").sum())

        c1, c2, c3 = st.columns(3)
        with c1:
            with st.container(border=True):
                st.metric("Ciclos Auditados", total_reg)
        with c2:
            with st.container(border=True):
                st.metric("Órdenes de Trabajo Generadas", total_alertas)
        with c3:
            with st.container(border=True):
                st.metric("Tasa de Falla del Turno", f"{(total_alertas / total_reg) * 100:.1f}%")

        with st.container(border=True):
            fig_scatter = px.scatter(
                df_lote, x="Rotational speed [rpm]", y="Torque [Nm]",
                color="Diagnostico", size="Riesgo_Falla_%",
                title="Mapa de Diagnóstico por Modo de Falla"
            )
            fig_scatter.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_scatter, use_container_width=True)

        with st.container(border=True):
            st.subheader("Detalle de Lecturas y Exportación")
            st.dataframe(df_lote, use_container_width=True)
            
            col_b1, col_b2 = st.columns(2)
            with col_b1:
                csv_resultado = df_lote.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="📥 Descargar Datos Evaluados (CSV)",
                    data=csv_resultado,
                    file_name="auditoria_turno.csv",
                    mime="text/csv"
                )
            with col_b2:
                pdf_bytes = generar_pdf_reporte(df_lote, total_reg, total_alertas)
                st.download_button(
                    label="📄 Descargar Orden de Trabajo (PDF)",
                    data=pdf_bytes,
                    file_name="orden_trabajo_predictivo.pdf",
                    mime="application/pdf"
                )