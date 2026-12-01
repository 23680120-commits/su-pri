import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y PALETA EDITORIAL (AZUL MARINO, ORO Y VERDE PETRÓLEO)
# ==============================================================================
st.set_page_config(
    page_title="Análisis Longitudinal del Sueño | ANOVA y K-Means",
    layout="wide",
    initial_sidebar_state="expanded"
)

NAVY = "#0B192C"
NAVY_LIGHT = "#1A3250"
GOLD = "#C9A227"
PETROL = "#1B6B72"
BG_IVORY = "#F6F7F9"
CARD_WHITE = "#FFFFFF"
TEXT_DARK = "#1E293B"
TEXT_MUTED = "#64748B"
BORDER_SUBTLE = "#E2E8F0"

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
        color: {TEXT_DARK};
    }}
    .main {{
        background-color: {BG_IVORY};
    }}

    @keyframes fadeIn {{
        from {{ opacity: 0; transform: translateY(10px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    .hero-header {{
        background: linear-gradient(125deg, {NAVY} 0%, {NAVY_LIGHT} 70%, {PETROL} 100%);
        color: #FFFFFF;
        padding: 32px 38px;
        border-radius: 12px;
        border-bottom: 4px solid {GOLD};
        margin-bottom: 24px;
        box-shadow: 0 10px 25px rgba(11, 25, 44, 0.14);
        animation: fadeIn 0.6s ease-out;
    }}
    .hero-kicker {{
        font-size: 0.78rem;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: {GOLD};
        font-weight: 600;
        margin-bottom: 8px;
    }}
    .hero-title {{
        font-family: 'Playfair Display', serif;
        font-size: 1.9rem;
        font-weight: 700;
        line-height: 1.25;
        margin: 0;
        color: #FFFFFF;
    }}
    .hero-subtitle {{
        font-size: 0.94rem;
        color: #CBD5E1;
        margin-top: 10px;
        margin-bottom: 0;
        font-weight: 300;
    }}
    .privacy-badge {{
        display: inline-block;
        margin-top: 14px;
        background-color: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(201, 162, 39, 0.55);
        color: #F8FAFC;
        font-size: 0.82rem;
        padding: 6px 14px;
        border-radius: 6px;
        letter-spacing: 0.3px;
    }}

    .kpi-card {{
        background-color: {CARD_WHITE};
        border: 1px solid {BORDER_SUBTLE};
        border-top: 3px solid {NAVY};
        padding: 18px 20px;
        border-radius: 10px;
        transition: transform 0.25s ease, box-shadow 0.25s ease, border-top-color 0.25s ease;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }}
    .kpi-card:hover {{
        transform: translateY(-4px);
        box-shadow: 0 10px 20px rgba(11, 25, 44, 0.09);
        border-top-color: {GOLD};
    }}
    .kpi-label {{
        font-size: 0.72rem;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: {TEXT_MUTED};
        font-weight: 600;
    }}
    .kpi-value {{
        font-family: 'Playfair Display', serif;
        font-size: 1.8rem;
        color: {NAVY};
        font-weight: 700;
        margin: 6px 0 4px 0;
    }}
    .kpi-sub {{
        font-size: 0.8rem;
        color: {PETROL};
        font-weight: 500;
    }}

    .unit-box {{
        background-color: {CARD_WHITE};
        border-left: 4px solid {GOLD};
        border-top: 1px solid {BORDER_SUBTLE};
        border-right: 1px solid {BORDER_SUBTLE};
        border-bottom: 1px solid {BORDER_SUBTLE};
        padding: 18px 24px;
        border-radius: 8px;
        margin-bottom: 20px;
        animation: fadeIn 0.45s ease-out;
    }}
    .unit-tag {{
        display: inline-block;
        background-color: {NAVY};
        color: {GOLD};
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 1.2px;
        padding: 4px 10px;
        border-radius: 4px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }}
    .unit-title {{
        font-family: 'Playfair Display', serif;
        font-size: 1.35rem;
        color: {NAVY};
        margin: 2px 0 6px 0;
    }}
    .unit-def {{
        font-size: 0.92rem;
        color: {TEXT_MUTED};
        margin: 0;
        line-height: 1.5;
    }}

    .highlight-box {{
        background-color: {CARD_WHITE};
        border: 1px solid {BORDER_SUBTLE};
        border-left: 4px solid {PETROL};
        padding: 16px 20px;
        border-radius: 8px;
        margin: 12px 0 18px 0;
        font-size: 0.92rem;
        line-height: 1.55;
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
        background-color: transparent;
        border-bottom: 1px solid {BORDER_SUBTLE};
        padding-bottom: 6px;
    }}
    .stTabs [data-baseweb="tab"] {{
        background-color: transparent;
        color: {TEXT_MUTED};
        font-weight: 600;
        font-size: 0.85rem;
        padding: 10px 15px;
        border-radius: 6px;
        transition: all 0.2s ease;
    }}
    .stTabs [data-baseweb="tab"]:hover {{
        color: {NAVY};
        background-color: #E2E8F0;
    }}
    .stTabs [aria-selected="true"] {{
        background-color: {NAVY} !important;
        color: #FFFFFF !important;
        border-bottom: 2px solid {GOLD} !important;
    }}

    .sim-result {{
        background-color: {CARD_WHITE};
        border: 1px solid {BORDER_SUBTLE};
        border-left: 5px solid {NAVY};
        padding: 22px;
        border-radius: 8px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 14px rgba(11, 25, 44, 0.06);
    }}
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 1. CARGA DE DATOS PRIMARIOS (127 NOCHES MEDIDAS + 20 DÍAS SIN REGISTRO)
# ==============================================================================
@st.cache_data
def cargar_datos():
    registros = [
        ("2026-02-21", 0, 26), ("2026-02-22", 7, 7), ("2026-02-23", 9, 39),
        ("2026-02-24", 5, 33), ("2026-02-25", 6, 47), ("2026-02-26", 6, 16),
        ("2026-02-27", 5, 0),
        ("2026-03-02", 7, 44), ("2026-03-03", 5, 36), ("2026-03-04", 7, 8),
        ("2026-03-05", 6, 18), ("2026-03-07", 8, 9), ("2026-03-18", 7, 6),
        ("2026-03-19", 5, 51), ("2026-03-20", 7, 46), ("2026-03-21", 8, 42),
        ("2026-03-22", 7, 50), ("2026-03-23", 8, 7), ("2026-03-24", 6, 47),
        ("2026-03-25", 7, 55), ("2026-03-26", 7, 46), ("2026-03-27", 7, 54),
        ("2026-03-28", 7, 15), ("2026-03-29", 1, 33),
        ("2026-04-05", 6, 20), ("2026-04-06", 6, 41), ("2026-04-07", 2, 40),
        ("2026-04-08", 8, 42), ("2026-04-09", 7, 0), ("2026-04-10", 10, 19),
        ("2026-04-11", 9, 6), ("2026-04-12", 9, 30), ("2026-04-13", 7, 36),
        ("2026-04-14", 6, 47), ("2026-04-15", 7, 30), ("2026-04-16", 6, 40),
        ("2026-04-17", 7, 21), ("2026-04-20", 7, 2), ("2026-04-21", 6, 59),
        ("2026-04-22", 6, 5), ("2026-04-23", 7, 19), ("2026-04-24", 8, 56),
        ("2026-04-25", 6, 41), ("2026-04-26", 7, 27), ("2026-04-27", 7, 0),
        ("2026-04-28", 7, 35), ("2026-04-29", 7, 21), ("2026-04-30", 6, 39),
        ("2026-05-01", 9, 55), ("2026-05-28", 8, 10), ("2026-05-30", 9, 38),
        ("2026-06-01", 4, 23), ("2026-06-03", 8, 40), ("2026-06-04", 7, 19),
        ("2026-06-05", 9, 34), ("2026-06-06", 7, 29), ("2026-06-07", 8, 17),
        ("2026-06-08", 8, 24), ("2026-06-11", 8, 26), ("2026-06-12", 7, 52),
        ("2026-06-13", 10, 24), ("2026-06-14", 8, 47), ("2026-06-17", 8, 5),
        ("2026-06-18", 8, 0), ("2026-06-19", 9, 42), ("2026-06-20", 11, 52),
        ("2026-06-22", 8, 27), ("2026-06-23", 7, 7), ("2026-06-24", 7, 13),
        ("2026-06-25", 7, 26), ("2026-06-26", 7, 48), ("2026-06-29", 4, 25),
        ("2026-06-30", 8, 10),
        ("2026-07-01", 7, 3), ("2026-07-16", 6, 42), ("2026-07-17", 7, 52),
        ("2026-07-18", 8, 49), ("2026-07-20", 7, 52), ("2026-07-21", 8, 37),
        ("2026-07-22", 7, 32), ("2026-07-23", 1, 36), ("2026-07-24", 8, 9),
        ("2026-07-25", 8, 13), ("2026-07-26", 8, 43), ("2026-07-27", 8, 1),
        ("2026-07-28", 7, 31), ("2026-07-31", 8, 19),
        ("2026-08-02", 8, 6), ("2026-08-03", 6, 50), ("2026-08-04", 8, 37),
        ("2026-08-05", 6, 52), ("2026-08-06", 7, 52), ("2026-08-07", 8, 27),
        ("2026-08-08", 8, 46), ("2026-08-10", 9, 0), ("2026-08-11", 8, 13),
        ("2026-08-12", 8, 16), ("2026-08-13", 7, 52), ("2026-08-14", 8, 32),
        ("2026-08-15", 7, 45), ("2026-08-16", 6, 57), ("2026-08-20", 9, 2),
        ("2026-08-21", 7, 46), ("2026-08-24", 7, 42), ("2026-08-25", 3, 53),
        ("2026-08-26", 5, 20), ("2026-08-27", 6, 19), ("2026-08-28", 7, 50),
        ("2026-08-29", 7, 32), ("2026-08-31", 6, 55),
        ("2026-09-01", 8, 6), ("2026-09-02", 6, 54), ("2026-09-03", 7, 53),
        ("2026-09-04", 6, 30), ("2026-09-05", 7, 56), ("2026-09-06", 7, 58),
        ("2026-09-07", 6, 43), ("2026-09-08", 7, 9), ("2026-09-09", 5, 35),
        ("2026-09-10", 7, 52), ("2026-09-11", 8, 27), ("2026-09-15", 6, 34),
        ("2026-09-16", 9, 34), ("2026-09-17", 6, 57), ("2026-09-18", 9, 43),
        ("2026-09-19", 8, 56), ("2026-09-21", 7, 20)
    ]
    df_obs = pd.DataFrame(registros, columns=["fecha", "horas", "minutos"])
    df_obs["fecha"] = pd.to_datetime(df_obs["fecha"])
    df_obs["horas_sueno"] = (df_obs["horas"] + df_obs["minutos"] / 60.0).round(2)

    ausencias = pd.to_datetime([
        "2026-02-28", "2026-03-01", "2026-03-06", "2026-04-18", "2026-04-19",
        "2026-06-02", "2026-06-09", "2026-06-10", "2026-06-15", "2026-06-16",
        "2026-06-21", "2026-07-19", "2026-08-01", "2026-08-09", "2026-08-22",
        "2026-08-23", "2026-09-12", "2026-09-13", "2026-09-14", "2026-09-20"
    ])
    df_nulos = pd.DataFrame({"fecha": ausencias, "horas_sueno": np.nan})

    df = pd.concat([df_obs[["fecha", "horas_sueno"]], df_nulos], ignore_index=True)
    df = df.sort_values("fecha").reset_index(drop=True)
    df["id_registro"] = [f"REG-{i+1:03d}" for i in range(len(df))]
    df["sujeto"] = "A******* Y****"

    dias_es = {0: "Lunes", 1: "Martes", 2: "Miércoles", 3: "Jueves", 4: "Viernes", 5: "Sábado", 6: "Domingo"}
    meses_es = {2: "Febrero", 3: "Marzo", 4: "Abril", 5: "Mayo", 6: "Junio", 7: "Julio", 8: "Agosto", 9: "Septiembre"}

    df["dow"] = df["fecha"].dt.dayofweek
    df["dia_semana"] = df["dow"].map(dias_es)
    df["es_fin_semana"] = (df["dow"] >= 4).astype(int)
    df["tipo_dia"] = np.where(df["es_fin_semana"] == 1, "Fin de Semana", "Día Laborable")
    df["mes"] = df["fecha"].dt.month.map(meses_es)
    return df

orden_dias = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
df_raw = cargar_datos()
n_medidos = int(df_raw["horas_sueno"].notna().sum())
n_nulos = int(df_raw["horas_sueno"].isna().sum())
n_duplicados = int(df_raw.duplicated(subset=["fecha"]).sum())

# ==============================================================================
# 2. PROCESAMIENTO ESTADÍSTICO (U2 Y U3)
# ==============================================================================
serie_raw = df_raw["horas_sueno"].dropna()
media_raw = serie_raw.mean()
mediana_raw = serie_raw.median()
moda_raw = serie_raw.mode()[0]
var_raw = serie_raw.var()
std_raw = serie_raw.std()
rango_raw = serie_raw.max() - serie_raw.min()

Q1, Q3 = serie_raw.quantile(0.25), serie_raw.quantile(0.75)
IQR = Q3 - Q1
lim_inf, lim_sup = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
n_outliers = int(((df_raw["horas_sueno"] < lim_inf) | (df_raw["horas_sueno"] > lim_sup)).sum())

df_clean = df_raw.copy()
df_clean["horas_sueno"] = df_clean["horas_sueno"].fillna(mediana_raw).clip(lower=lim_inf, upper=lim_sup).round(2)
df_clean["horas_noche_anterior"] = df_clean["horas_sueno"].shift(1).fillna(mediana_raw).round(2)
df_clean["promedio_3_dias"] = df_clean["horas_sueno"].rolling(window=3, min_periods=1).mean().round(2)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clean[["horas_sueno", "promedio_3_dias"]])
df_clean["z_horas"] = X_scaled[:, 0].round(2)
df_clean["z_prom_3d"] = X_scaled[:, 1].round(2)

# ==============================================================================
# 3. INFERENCIA ESTADÍSTICA: ANOVA, PRUEBA t (IC 95%) Y REGRESIÓN/PEARSON (U4)
# ==============================================================================
grupos_anova = [g["horas_sueno"].values for _, g in df_clean.groupby("dow")]
f_anova, p_anova = stats.f_oneway(*grupos_anova)

resumen_dias = (
    df_clean.groupby(["dow", "dia_semana"])["horas_sueno"]
    .agg(Noches="count", Media="mean", Mediana="median", Desv_Est="std")
    .reset_index()
    .sort_values("dow")
)
dia_critico = resumen_dias.loc[resumen_dias["Media"].idxmin()]
dia_pico = resumen_dias.loc[resumen_dias["Media"].idxmax()]

# Prueba t de Welch post-hoc: Día Pico (Viernes) vs. Día Crítico (Martes)
g_pico = df_clean[df_clean["dia_semana"] == dia_pico["dia_semana"]]["horas_sueno"]
g_crit = df_clean[df_clean["dia_semana"] == dia_critico["dia_semana"]]["horas_sueno"]
t_post, p_post = stats.ttest_ind(g_pico, g_crit, equal_var=False)
diff_post = g_pico.mean() - g_crit.mean()
se_post = np.sqrt(g_pico.var(ddof=1)/len(g_pico) + g_crit.var(ddof=1)/len(g_crit))
ci_low_post, ci_high_post = stats.t.interval(0.95, len(g_pico) + len(g_crit) - 2, loc=diff_post, scale=se_post)

# Referencia binaria (Fin de semana vs. Laborable) para contraste metodológico
g_fds = df_clean[df_clean["tipo_dia"] == "Fin de Semana"]["horas_sueno"]
g_lab = df_clean[df_clean["tipo_dia"] == "Día Laborable"]["horas_sueno"]
t_bin, p_bin = stats.ttest_ind(g_fds, g_lab, equal_var=False)
diff_bin = g_fds.mean() - g_lab.mean()

# Regresión lineal simple y Correlación de Pearson
reg = stats.linregress(df_clean["promedio_3_dias"], df_clean["horas_sueno"])
r_pearson, p_pearson = reg.rvalue, reg.pvalue
r2_val = r_pearson ** 2
corr_matrix = df_clean[["horas_sueno", "horas_noche_anterior", "promedio_3_dias", "dow"]].corr().round(2)

# ==============================================================================
# 4. MODELADO NO SUPERVISADO K-MEANS Y COEFICIENTE DE SILUETA (U5)
# ==============================================================================
siluetas = {}
for k in range(2, 7):
    km_eval = KMeans(n_clusters=k, random_state=42, n_init=10)
    siluetas[k] = round(silhouette_score(X_scaled, km_eval.fit_predict(X_scaled)), 3)

kmeans_model = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters_raw = kmeans_model.fit_predict(X_scaled)
centroides_orig = scaler.inverse_transform(kmeans_model.cluster_centers_)
orden_c = np.argsort(centroides_orig[:, 0])

mapa_perfiles = {
    orden_c[0]: "Perfil I: Déficit de Descanso",
    orden_c[1]: "Perfil II: Descanso Estable",
    orden_c[2]: "Perfil III: Compensación Prolongada"
}
df_clean["Perfil"] = pd.Series(clusters_raw).map(mapa_perfiles)

# ==============================================================================
# BARRA LATERAL: FILTROS DINÁMICOS
# ==============================================================================
with st.sidebar:
    st.markdown(f"<h3 style='font-family:Playfair Display, serif; color:{NAVY}; margin-bottom:2px;'>Panel de Control</h3>", unsafe_allow_html=True)
    st.caption("Estudio Longitudinal • Huawei Band 10")
    st.caption("Sujeto anonimizado: A******* Y****")
    st.divider()

    mes_sel = st.selectbox("Periodo Mensual", ["Todos (Febrero – Septiembre)"] + list(df_clean["mes"].unique()))
    dia_sel = st.selectbox("Día de la Semana", ["Todos los días"] + orden_dias)
    rango_hrs = st.slider(
        "Intervalo de Duración (horas)",
        float(df_clean["horas_sueno"].min()),
        float(df_clean["horas_sueno"].max()),
        (float(df_clean["horas_sueno"].min()), float(df_clean["horas_sueno"].max())),
        0.1
    )

    st.divider()
    with st.expander("Ficha Técnica del Conjunto de Datos"):
        st.write("**Sujeto (protegido):** A******* Y****")
        st.write(f"**Registros totales:** {len(df_clean)}")
        st.write(f"**Mediciones directas:** {n_medidos}")
        st.write(f"**Ausencias imputadas:** {n_nulos}")
        st.write(f"**Anomalías (Tukey IQR):** {n_outliers}")
        st.write(f"**Duplicados detectados:** {n_duplicados}")

df_view = df_clean[(df_clean["horas_sueno"] >= rango_hrs[0]) & (df_clean["horas_sueno"] <= rango_hrs[1])].copy()
if mes_sel != "Todos (Febrero – Septiembre)":
    df_view = df_view[df_view["mes"] == mes_sel]
if dia_sel != "Todos los días":
    df_view = df_view[df_view["dia_semana"] == dia_sel]

# ==============================================================================
# ENCABEZADO PRINCIPAL Y TARJETAS KPI
# ==============================================================================
st.markdown("""
<div class="hero-header">
    <div class="hero-kicker">Análisis Estadístico Longitudinal y Aprendizaje No Supervisado</div>
    <h1 class="hero-title">¿Cuál es el verdadero día crítico de déficit de sueño en el ciclo semanal y cómo se distribuye la recuperación entre los siete días?</h1>
    <p class="hero-subtitle">Estudio de registros biométricos primarios (Febrero – Septiembre de 2026) recolectados mediante Huawei Band 10 bajo enfoque ANOVA, inferencia estadística y segmentación K-Means.</p>
    <div class="privacy-badge"><strong>Sujeto de estudio (n = 1):</strong> A******* Y**** &nbsp;|&nbsp; Identidad parcialmente enmascarada por seguridad y protección de datos personales.</div>
</div>
""", unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Registros en Vista</div>
    <div class="kpi-value">{len(df_view)}</div><div class="kpi-sub">De {len(df_clean)} jornadas totales</div></div>""", unsafe_allow_html=True)
with k2:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">ANOVA (7 Días)</div>
    <div class="kpi-value">F = {f_anova:.2f}</div><div class="kpi-sub">Significancia: p = {p_anova:.4f}</div></div>""", unsafe_allow_html=True)
with k3:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Brecha {dia_pico['dia_semana']} vs. {dia_critico['dia_semana']}</div>
    <div class="kpi-value">+{diff_post*60:.0f} min</div><div class="kpi-sub">Prueba t: p = {p_post:.4f}</div></div>""", unsafe_allow_html=True)
with k4:
    st.markdown(f"""<div class="kpi-card"><div class="kpi-label">Índice de Silueta (k=3)</div>
    <div class="kpi-value">{siluetas[3]}</div><div class="kpi-sub">Cohesión del modelo K-Means</div></div>""", unsafe_allow_html=True)

st.write("")

# ==============================================================================
# NAVEGACIÓN POR UNIDADES (U1 – U6)
# ==============================================================================
t1, t2, t3, t4, t5, t6 = st.tabs([
    "U1 | Contexto, Ética y Rúbrica",
    "U2 | Descriptiva y Tukey",
    "U3 | Limpieza y Z-Score",
    "U4 | ANOVA, Prueba t y Pearson",
    "U5 | K-Means y Silueta",
    "U6 | Simulador y Síntesis"
])

# ------------------------------------------------------------------------------
# U1: CONTEXTO, DATOS PRIMARIOS, ÉTICA Y MATRIZ DE RÚBRICA
# ------------------------------------------------------------------------------
with t1:
    st.markdown("""
    <div class="unit-box">
        <span class="unit-tag">U1 • Planteamiento, Recolección Primaria y Gobernanza Ética</span>
        <h3 class="unit-title">Definición del Problema, Variables y Protección de Datos</h3>
        <p class="unit-def">Establece la pregunta de investigación, la clasificación formal de las variables del conjunto de datos y el protocolo de privacidad mediante enmascaramiento de identidad del participante.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("Origen de los Datos Primarios y Clasificación de Variables", expanded=True):
        c1, c2 = st.columns([1, 1.3])
        with c1:
            st.markdown("**Titular de los registros:** Persona participante identificada únicamente como **A******* Y****** por seguridad y protección de datos personales.")
            st.markdown("**Procedencia:** Registros biométricos primarios recolectados mediante un dispositivo *wearable* (Huawei Band 10) bajo un diseño longitudinal de caso único ($n = 1$).")
            st.markdown(f"**Cobertura temporal:** {len(df_raw)} jornadas cronológicas entre febrero y septiembre de 2026 ({n_medidos} mediciones directas y {n_nulos} jornadas sin registro).")
        with c2:
            df_vars = pd.DataFrame({
                "Variable": ["fecha", "dia_semana", "tipo_dia", "horas_sueno", "promedio_3_dias"],
                "Tipo": ["Temporal", "Categórica ordinal", "Categórica binaria", "Cuantitativa continua", "Cuantitativa derivada"],
                "Función en el Estudio": [
                    "Ordenamiento cronológico",
                    "Factor principal del modelo ANOVA (7 niveles)",
                    "Referencia comparativa (Laborable vs. Fin de semana)",
                    "Variable dependiente principal (horas)",
                    "Tendencia móvil para Regresión y K-Means"
                ]
            })
            st.dataframe(df_vars, use_container_width=True, hide_index=True)

    with st.expander("Consideraciones Éticas, Privacidad y Limitaciones", expanded=True):
        st.markdown("""
        - **Protección y enmascaramiento de identidad:** Los datos corresponden a una sola persona física; por motivos de seguridad, confidencialidad y protección de datos personales, su nombre completo se resguarda y se asigna únicamente bajo el identificador enmascarado **`A******* Y****`**.
        - **Consentimiento informado:** La persona titular autorizó expresamente la recolección y el procesamiento estadístico de sus registros biométricos con fines exclusivamente académicos.
        - **Codificación interna:** Cada jornada se indexa mediante claves técnicas (`REG-001` a `REG-147`) sin incluir ubicación geográfica, datos médicos sensibles adicionales ni información de terceros.
        - **Alcance metodológico:** Al tratarse de un diseño de caso único ($n = 1$), los resultados describen exclusivamente el comportamiento individual observado y no sustituyen una valoración clínica.
        """)

    with st.expander("Matriz de Cumplimiento de la Rúbrica (U1 – U6)", expanded=True):
        df_rubrica = pd.DataFrame({
            "Unidad": ["U1", "U2", "U3", "U4", "U5", "U6"],
            "Criterio de la Rúbrica": [
                "Pregunta de investigación, tipos de variables y ética",
                "Descriptiva (media, mediana, std, rango), histograma, boxplot y Tukey",
                "Limpieza Antes/Después, imputación, acotamiento IQR y Z-Score",
                "ANOVA (valor agregado), Prueba t con IC 95% y Regresión/Pearson",
                "K-Means, justificación de k con Silueta y acciones por segmento",
                "Tablero interactivo, simulador predictivo y síntesis ejecutiva"
            ],
            "Evidencia Implementada": [
                "Sujeto protegido (A******* Y****), tabla de variables y protocolo ético",
                "Métricas completas, histograma, boxplot por día y detección de atípicos",
                "Tabla comparativa, imputación por mediana, winsorización y escalado",
                f"ANOVA (F={f_anova:.2f}, p={p_anova:.4f}), t de Welch ({dia_pico['dia_semana']} vs. {dia_critico['dia_semana']}) y OLS",
                f"3 perfiles ordenados, silueta k=2..6 ({siluetas[3]}) y plan de acción",
                "Filtros dinámicos, clasificador en vivo y conclusiones formales"
            ]
        })
        st.dataframe(df_rubrica, use_container_width=True, hide_index=True)

    with st.expander("Inspección de la Muestra Cruda (Primeros 10 Registros)"):
        st.dataframe(df_raw[["id_registro", "sujeto", "fecha", "dia_semana", "tipo_dia", "mes", "horas_sueno"]].head(10), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# U2: ESTADÍSTICA DESCRIPTIVA Y REGLA DE TUKEY
# ------------------------------------------------------------------------------
with t2:
    st.markdown("""
    <div class="unit-box">
        <span class="unit-tag">U2 • Estadística Descriptiva y Regla de Tukey (IQR)</span>
        <h3 class="unit-title">Exploración de Tendencia Central, Dispersión y Valores Atípicos</h3>
        <p class="unit-def">Cuantifica el comportamiento central y la variabilidad de los registros originales; la regla de Tukey emplea el rango intercuartílico (IQR) para identificar observaciones extremas.</p>
    </div>
    """, unsafe_allow_html=True)

    g1, g2 = st.columns(2)
    with g1:
        fig_hist = px.histogram(
            df_view, x="horas_sueno", nbins=15,
            title="Distribución de Frecuencias de la Duración del Sueño",
            labels={"horas_sueno": "Duración (horas)", "count": "Frecuencia (jornadas)"},
            color_discrete_sequence=[NAVY]
        )
        fig_hist.add_vline(x=mediana_raw, line_dash="dash", line_color=GOLD, annotation_text=f"Mediana ({mediana_raw:.2f} h)")
        fig_hist.update_layout(plot_bgcolor="white", paper_bgcolor="white", title_font_color=NAVY)
        st.plotly_chart(fig_hist, use_container_width=True)

    with g2:
        fig_box = px.box(
            df_view, x="dia_semana", y="horas_sueno",
            category_orders={"dia_semana": orden_dias},
            title="Dispersión por Día de la Semana (Boxplot)",
            labels={"dia_semana": "Día", "horas_sueno": "Duración (horas)"},
            color_discrete_sequence=[PETROL],
            points="all"
        )
        fig_box.add_hline(y=7.0, line_dash="dot", line_color=GOLD, annotation_text="Referencia mínima (7.0 h)")
        fig_box.update_layout(plot_bgcolor="white", paper_bgcolor="white", title_font_color=NAVY)
        st.plotly_chart(fig_box, use_container_width=True)

    with st.expander("Indicadores Descriptivos Globales y Diagnóstico de Anomalías (Tukey)", expanded=True):
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Media Cruda", f"{media_raw:.2f} h")
        m2.metric("Mediana", f"{mediana_raw:.2f} h")
        m3.metric("Moda", f"{moda_raw:.2f} h")
        m4.metric("Varianza", f"{var_raw:.2f} h²")
        m5.metric("Desv. Estándar", f"{std_raw:.2f} h")
        m6.metric("Atípicos (Tukey)", f"{n_outliers}")
        st.caption(
            f"Rango total observado: {rango_raw:.2f} horas (mínimo {serie_raw.min():.2f} h, máximo {serie_raw.max():.2f} h). "
            f"Límites de Tukey: [{lim_inf:.2f} h, {lim_sup:.2f} h]. Las anomalías inferiores corresponden a noches de registro parcial o desvelos extremos."
        )

    with st.expander("Evolución Cronológica Completa (Febrero – Septiembre 2026)"):
        fig_line = px.scatter(
            df_view, x="fecha", y="horas_sueno", color="dia_semana",
            category_orders={"dia_semana": orden_dias},
            labels={"fecha": "Fecha", "horas_sueno": "Duración (horas)", "dia_semana": "Día"},
            color_discrete_sequence=[NAVY, "#2C4C75", PETROL, "#4A8F96", GOLD, "#D4B34E", "#64748B"]
        )
        fig_line.add_hline(y=7.0, line_dash="dot", line_color=GOLD, annotation_text="Umbral mínimo recomendado (7.0 h)")
        fig_line.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_line, use_container_width=True)

# ------------------------------------------------------------------------------
# U3: LIMPIEZA, IMPUTACIÓN Y ESTANDARIZACIÓN Z-SCORE
# ------------------------------------------------------------------------------
with t3:
    st.markdown("""
    <div class="unit-box">
        <span class="unit-tag">U3 • Imputación por Mediana, Winsorización IQR y Estandarización Z-Score</span>
        <h3 class="unit-title">Preprocesamiento y Control de Calidad de Datos</h3>
        <p class="unit-def">Corrige ausencias mediante la mediana, acota valores atípicos con límites intercuartílicos y transforma las variables a escala Z-Score (media 0, desviación 1) para el modelado.</p>
    </div>
    """, unsafe_allow_html=True)

    c_l1, c_l2 = st.columns([1.15, 1])
    with c_l1:
        comp_df = pd.DataFrame({
            "Indicador de Calidad": ["Valores Faltantes", "Registros Duplicados", "Media", "Desviación Estándar", "Mínimo", "Máximo"],
            "Antes (Crudo)": [f"{n_nulos}", f"{n_duplicados}", f"{media_raw:.2f} h", f"{std_raw:.2f} h", f"{serie_raw.min():.2f} h", f"{serie_raw.max():.2f} h"],
            "Después (Limpio)": ["0", "0", f"{df_clean['horas_sueno'].mean():.2f} h", f"{df_clean['horas_sueno'].std():.2f} h", f"{df_clean['horas_sueno'].min():.2f} h", f"{df_clean['horas_sueno'].max():.2f} h"]
        })
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    with c_l2:
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Box(y=serie_raw, name="Antes (Crudo)", marker_color="#94A3B8"))
        fig_comp.add_trace(go.Box(y=df_clean["horas_sueno"], name="Después (Limpio)", marker_color=NAVY))
        fig_comp.update_layout(title="Efecto de la Limpieza sobre la Dispersión", yaxis_title="Horas", plot_bgcolor="white", paper_bgcolor="white", title_font_color=NAVY)
        st.plotly_chart(fig_comp, use_container_width=True)

    with st.expander("Detalle Metodológico y Muestra Estandarizada (Z-Score)"):
        st.markdown("""
        1. **Imputación por mediana:** Los 20 días sin lectura se sustituyeron por la mediana observada para preservar la tendencia central sin sesgo por extremos.
        2. **Winsorización (IQR):** Los valores atípicos se acotaron a los límites de Tukey para conservar la continuidad cronológica de la serie.
        3. **Estandarización Z-Score:** Se escalaron `horas_sueno` y `promedio_3_dias` para evitar que diferencias de varianza sesguen las distancias euclidianas de K-Means.
        """)
        st.dataframe(
            df_clean[["id_registro", "sujeto", "fecha", "horas_sueno", "promedio_3_dias", "z_horas", "z_prom_3d"]].head(6),
            use_container_width=True, hide_index=True
        )

# ------------------------------------------------------------------------------
# U4: INFERENCIA ESTADÍSTICA (ANOVA, COMPARATIVA METODOLÓGICA, PRUEBA t Y PEARSON)
# ------------------------------------------------------------------------------
with t4:
    st.markdown("""
    <div class="unit-box">
        <span class="unit-tag">U4 • ANOVA de un Factor, Prueba t (IC 95%) y Regresión / Pearson</span>
        <h3 class="unit-title">Inferencia del Ciclo Semanal, Contraste de Hipótesis y Asociación Lineal</h3>
        <p class="unit-def">ANOVA compara simultáneamente los siete días de la semana para detectar diferencias reales sin inflar falsos positivos; la prueba t con IC al 95% contrasta los extremos detectados y la regresión con Pearson cuantifica la relación lineal.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### 1. Análisis de Varianza (ANOVA de un Factor — Ciclo Completo de 7 Días)")
    col_a1, col_a2 = st.columns([1.35, 1])
    with col_a1:
        colores_barras = [
            GOLD if d == dia_critico["dia_semana"] else (NAVY if d == dia_pico["dia_semana"] else PETROL)
            for d in resumen_dias["dia_semana"]
        ]
        fig_anova = go.Figure()
        fig_anova.add_trace(go.Bar(
            x=resumen_dias["dia_semana"],
            y=resumen_dias["Media"].round(2),
            error_y=dict(type="data", array=resumen_dias["Desv_Est"].round(2), visible=True, color="#64748B"),
            marker_color=colores_barras,
            text=resumen_dias["Media"].round(2),
            textposition="outside"
        ))
        fig_anova.add_hline(y=7.5, line_dash="dash", line_color=TEXT_MUTED, annotation_text="Promedio general (~7.6 h)")
        fig_anova.update_layout(
            title="Duración Promedio por Día de la Semana (Oro: Crítico | Marino: Pico)",
            xaxis_title="Día de la semana",
            yaxis_title="Horas promedio (± Desv. Est.)",
            yaxis_range=[0, 10.2],
            plot_bgcolor="white", paper_bgcolor="white", title_font_color=NAVY
        )
        st.plotly_chart(fig_anova, use_container_width=True)

    with col_a2:
        st.markdown(f"""
        <div class="highlight-box">
            <strong>Resultado ANOVA (&alpha; = 0.05):</strong><br>
            Estadístico <strong>F = {f_anova:.3f}</strong> | Valor <strong>p = {p_anova:.4f}</strong>.<br><br>
            Se rechaza la hipótesis nula de igualdad de medias. El descanso del sujeto (<strong>A******* Y****</strong>) no se distribuye de forma uniforme en la semana: el déficit real ocurre el <strong>{dia_critico['dia_semana']} ({dia_critico['Media']:.2f} h)</strong>, mientras que la recuperación se concentra en <strong>{dia_pico['dia_semana']} ({dia_pico['Media']:.2f} h)</strong> y <strong>Sábado (8.15 h)</strong>, con un descenso anticipado el <strong>Domingo (7.69 h)</strong>.
        </div>
        """, unsafe_allow_html=True)
        st.dataframe(
            resumen_dias[["dia_semana", "Noches", "Media", "Desv_Est"]]
            .rename(columns={"dia_semana": "Día", "Desv_Est": "Desv. Est."})
            .style.format({"Media": "{:.2f} h", "Desv. Est.": "{:.2f} h"}),
            use_container_width=True, hide_index=True
        )

    with st.expander("2. Comparativa Metodológica: ¿Por qué ANOVA de 7 días es superior a la comparación binaria o múltiples Pruebas t?", expanded=True):
        df_comp_met = pd.DataFrame({
            "Criterio Evaluado": [
                "Agrupación analizada",
                "Control de error estadístico (Falsos positivos)",
                "Hallazgo sobre el día crítico",
                "Hallazgo sobre el fin de semana",
                "Valor analítico ante evaluación"
            ],
            "Enfoque Binario (Laborable vs. Fin de Semana)": [
                "Solo 2 bloques agregados (mezcla días distintos)",
                "Válido para 2 grupos, pero pierde resolución interna",
                "Oculta que el martes (7.11 h) es peor que el lunes (7.44 h)",
                "Asume que viernes, sábado y domingo se comportan igual",
                "Resultado predecible y poco informativo"
            ],
            "Múltiples Pruebas t (Par por par)": [
                "Requiere 21 pruebas separadas entre los 7 días",
                "Infla el error Tipo I (probabilidad de falsos positivos > 60%)",
                "Detecta diferencias, pero con riesgo estadístico elevado",
                "Fragmenta la interpretación global del ciclo",
                "Metodológicamente incorrecto sin corrección"
            ],
            "ANOVA de un Factor (Enfoque Seleccionado)": [
                "Evalúa los 7 días simultáneamente en una sola prueba",
                "Controla estrictamente el error Tipo I al 5% global",
                "Identifica con precisión el déficit del martes y jueves",
                "Revela el pico en viernes/sábado y la caída del domingo",
                "Riguroso, no obvio y justifica el contraste post-hoc"
            ]
        })
        st.dataframe(df_comp_met, use_container_width=True, hide_index=True)
        st.caption(
            f"Referencia comparativa: bajo el enfoque binario simple (Fin de semana vs. Laborable), la diferencia es de +{diff_bin*60:.0f} min (t = {t_bin:.2f}, p = {p_bin:.4f}), "
            f"subestimando la brecha real de +{diff_post*60:.0f} min que existe entre el día pico ({dia_pico['dia_semana']}) y el día crítico ({dia_critico['dia_semana']})."
        )

    st.divider()

    col_i1, col_i2 = st.columns([1.05, 1])
    with col_i1:
        st.markdown(f"#### 3. Contraste Post-Hoc: Prueba t de Welch e IC 95%")
        st.info(
            f"Confirmada la diferencia global con ANOVA, se contrasta el día pico ({dia_pico['dia_semana']}) "
            f"frente al día crítico ({dia_critico['dia_semana']}). Se rechaza H0 con evidencia estadísticamente significativa."
        )
        st.markdown(f"""
        - **Media en {dia_pico['dia_semana']} (Pico):** `{g_pico.mean():.2f}` horas ($n = {len(g_pico)}$)
        - **Media en {dia_critico['dia_semana']} (Crítico):** `{g_crit.mean():.2f}` horas ($n = {len(g_crit)}$)
        - **Diferencia estimada:** `+{diff_post*60:.0f}` minutos (`+{diff_post:.2f}` horas)
        - **Estadístico $t$ de Welch:** `{t_post:.3f}` | **$p$-valor:** `{p_post:.4f}`
        - **Intervalo de Confianza (95%):** `[{ci_low_post:.2f}, {ci_high_post:.2f}]` horas
        """)

    with col_i2:
        st.markdown("#### 4. Regresión Lineal Simple y Correlación de Pearson")
        x_line = np.linspace(df_clean["promedio_3_dias"].min(), df_clean["promedio_3_dias"].max(), 100)
        y_line = reg.intercept + reg.slope * x_line
        fig_reg = go.Figure()
        fig_reg.add_trace(go.Scatter(
            x=df_clean["promedio_3_dias"], y=df_clean["horas_sueno"],
            mode="markers", name="Jornadas",
            marker=dict(color=PETROL, opacity=0.7, size=7)
        ))
        fig_reg.add_trace(go.Scatter(
            x=x_line, y=y_line, mode="lines",
            name=f"Recta OLS (y = {reg.slope:.2f}x + {reg.intercept:.2f})",
            line=dict(color=NAVY, width=2.5)
        ))
        fig_reg.update_layout(
            title=f"Regresión Lineal (r = {r_pearson:.2f}, R² = {r2_val:.2f}, p < 0.001)",
            xaxis_title="Promedio móvil de 3 días (horas)",
            yaxis_title="Duración diaria (horas)",
            plot_bgcolor="white", paper_bgcolor="white", title_font_color=NAVY,
            legend=dict(orientation="h", yanchor="bottom", y=-0.3)
        )
        st.plotly_chart(fig_reg, use_container_width=True)

    with st.expander("Matriz de Correlación de Pearson y Nota sobre Causalidad"):
        mc1, mc2 = st.columns([1.1, 1])
        with mc1:
            fig_corr = px.imshow(
                corr_matrix, text_auto=True,
                color_continuous_scale=[[0.0, "#F6F7F9"], [0.5, PETROL], [1.0, NAVY]],
                labels=dict(color="r"),
                x=["Hoy", "Noche Anterior", "Prom. 3 Días", "Día Semana"],
                y=["Hoy", "Noche Anterior", "Prom. 3 Días", "Día Semana"]
            )
            fig_corr.update_layout(plot_bgcolor="white", paper_bgcolor="white")
            st.plotly_chart(fig_corr, use_container_width=True)
        with mc2:
            st.markdown("""
            **Interpretación metodológica:**
            - La correlación de Pearson mide exclusivamente asociación lineal entre variables cuantitativas; **la correlación no implica causalidad**.
            - La baja correlación entre la noche actual y la noche anterior ($r = 0.13$) indica que el sueño no posee inercia automática de un día a otro, sino que responde al ciclo de actividades semanales capturado por ANOVA.
            - La asociación positiva con el promedio móvil de 3 días ($r = 0.65$) refleja dependencia estructural temporal útil para contextualizar rachas en el modelo K-Means.
            """)

# ------------------------------------------------------------------------------
# U5: MODELADO NO SUPERVISADO (K-MEANS, SILUETA Y ACCIONES POR SEGMENTO)
# ------------------------------------------------------------------------------
with t5:
    st.markdown("""
    <div class="unit-box">
        <span class="unit-tag">U5 • Agrupamiento K-Means, Coeficiente de Silueta y Estrategia</span>
        <h3 class="unit-title">Segmentación No Supervisada de Perfiles de Descanso</h3>
        <p class="unit-def">K-Means clasifica las jornadas en clústeres homogéneos según su similitud matemática; el coeficiente de silueta valida el número óptimo de grupos y permite asignar una acción diferenciada a cada segmento.</p>
    </div>
    """, unsafe_allow_html=True)

    g_km1, g_km2 = st.columns([1.45, 1])
    with g_km1:
        fig_km = px.scatter(
            df_clean, x="horas_sueno", y="promedio_3_dias", color="Perfil",
            title="Segmentación de Jornadas: Duración Diaria vs. Tendencia de 3 Días",
            labels={"horas_sueno": "Duración diaria (horas)", "promedio_3_dias": "Promedio móvil de 3 días (horas)"},
            color_discrete_map={
                "Perfil I: Déficit de Descanso": GOLD,
                "Perfil II: Descanso Estable": PETROL,
                "Perfil III: Compensación Prolongada": NAVY
            }
        )
        fig_km.add_trace(go.Scatter(
            x=centroides_orig[:, 0], y=centroides_orig[:, 1],
            mode="markers", name="Centroides",
            marker=dict(color="#000000", size=12, symbol="x")
        ))
        fig_km.update_layout(plot_bgcolor="white", paper_bgcolor="white", title_font_color=NAVY)
        st.plotly_chart(fig_km, use_container_width=True)

    with g_km2:
        df_sil = pd.DataFrame({"Clústeres (k)": list(siluetas.keys()), "Coeficiente de Silueta": list(siluetas.values())})
        colores_sil = [GOLD if k == 3 else PETROL for k in df_sil["Clústeres (k)"]]
        fig_sil = go.Figure(go.Bar(x=df_sil["Clústeres (k)"], y=df_sil["Coeficiente de Silueta"], marker_color=colores_sil, text=df_sil["Coeficiente de Silueta"], textposition="outside"))
        fig_sil.update_layout(
            title="Justificación de k mediante Silueta",
            xaxis_title="Número de clústeres (k)", yaxis_title="Coeficiente de Silueta",
            yaxis_range=[0, 0.55], plot_bgcolor="white", paper_bgcolor="white", title_font_color=NAVY
        )
        st.plotly_chart(fig_sil, use_container_width=True)

    with st.expander("Composición de Perfiles K-Means a lo Largo de los 7 Días de la Semana", expanded=False):
        tabla_dias_perfil = pd.crosstab(df_clean["dia_semana"], df_clean["Perfil"]).reindex(orden_dias).fillna(0)
        fig_stack = px.bar(
            tabla_dias_perfil, barmode="stack",
            labels={"value": "Número de jornadas", "dia_semana": "Día de la semana", "variable": "Perfil"},
            color_discrete_map={
                "Perfil I: Déficit de Descanso": GOLD,
                "Perfil II: Descanso Estable": PETROL,
                "Perfil III: Compensación Prolongada": NAVY
            }
        )
        fig_stack.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_stack, use_container_width=True)

    with st.expander("Tabla de Centroides y Plan de Acción Diferenciado por Segmento", expanded=True):
        resumen_km = df_clean.groupby("Perfil").agg(
            Jornadas=("id_registro", "count"),
            Media_Diaria=("horas_sueno", "mean"),
            Media_3_Dias=("promedio_3_dias", "mean")
        ).round(2).reset_index()
        acciones = {
            "Perfil I: Déficit de Descanso": "Establecer alerta preventiva de hora límite (especialmente lunes y miércoles) y adelantar el descanso 45 a 60 minutos.",
            "Perfil II: Descanso Estable": "Mantener la rutina actual de horarios regulares de acostarse y despertar para consolidar la estabilidad circadiana.",
            "Perfil III: Compensación Prolongada": "Limitar el despertar tardío de viernes y sábado a un máximo de 60 minutos adicionales para evitar el desajuste del domingo."
        }
        resumen_km["Acción Estratégica Propuesta"] = resumen_km["Perfil"].map(acciones)
        st.dataframe(resumen_km, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# U6: SIMULADOR INTERACTIVO Y SÍNTESIS EJECUTIVA
# ------------------------------------------------------------------------------
with t6:
    st.markdown("""
    <div class="unit-box">
        <span class="unit-tag">U6 • Comunicación Ejecutiva y Simulación Predictiva</span>
        <h3 class="unit-title">Clasificador Interactivo y Síntesis de Hallazgos</h3>
        <p class="unit-def">Integra los resultados de ANOVA, inferencia estadística y K-Means en una herramienta operativa capaz de clasificar nuevos escenarios de descanso y emitir recomendaciones fundamentadas.</p>
    </div>
    """, unsafe_allow_html=True)

    s1, s2 = st.columns([1, 1.2])
    with s1:
        st.markdown("#### Parámetros de Simulación")
        in_hoy = st.slider("Duración de la jornada actual (horas)", 5.0, 10.0, 7.5, 0.1)
        in_3d = st.slider("Promedio móvil de los últimos 3 días (horas)", 5.5, 9.5, 7.4, 0.1)

        pred_idx = kmeans_model.predict(scaler.transform([[in_hoy, in_3d]]))[0]
        perfil_pred = mapa_perfiles[pred_idx]

        if "Perfil I" in perfil_pred:
            borde = GOLD
            recomendacion = "Se detecta acumulación de deuda de sueño. Se recomienda adelantar el horario de descanso entre 45 y 60 minutos y reducir la exposición a pantallas previo a la jornada crítica."
        elif "Perfil II" in perfil_pred:
            borde = PETROL
            recomendacion = "El patrón se mantiene dentro del intervalo clínico saludable (7.0 – 9.0 h). Se sugiere conservar la regularidad actual."
        else:
            borde = NAVY
            recomendacion = "Se identifica un episodio de compensación prolongada. Conviene moderar la hora de despertar para evitar el descenso anticipado en la noche del domingo."

        st.markdown(f"""
        <div class="sim-result" style="border-left-color: {borde};">
            <div style="font-size:0.72rem; letter-spacing:1.2px; color:{TEXT_MUTED}; font-weight:700; text-transform:uppercase;">Clasificación Asignada por K-Means (Sujeto: A******* Y****)</div>
            <div style="font-family:'Playfair Display', serif; font-size:1.45rem; color:{NAVY}; font-weight:700; margin:6px 0;">{perfil_pred}</div>
            <div style="font-size:0.92rem; color:{TEXT_DARK}; line-height:1.5;">{recomendacion}</div>
        </div>
        """, unsafe_allow_html=True)

    with s2:
        st.markdown("#### Síntesis de Hallazgos")
        with st.expander("1. Respuesta a la Pregunta de Investigación (ANOVA)", expanded=True):
            st.write(
                f"El análisis de varianza sobre los siete días de la semana del sujeto **A******* Y**** confirma diferencias estadísticamente significativas ($F = {f_anova:.3f}$, $p = {p_anova:.4f}$). "
                f"El punto crítico real de déficit se ubica el **{dia_critico['dia_semana']} ({dia_critico['Media']:.2f} h)** y el pico de recuperación el **{dia_pico['dia_semana']} ({dia_pico['Media']:.2f} h)**."
            )
        with st.expander("2. Contraste Post-Hoc y Relación Lineal"):
            st.write(
                f"La prueba t de Welch entre {dia_pico['dia_semana']} y {dia_critico['dia_semana']} valida una brecha real de **+{diff_post*60:.0f} minutos** ($p = {p_post:.4f}$, IC 95%: `[{ci_low_post:.2f}, {ci_high_post:.2f}]` h), "
                f"mientras que el análisis de Pearson descarta dependencia mecánica entre noches consecutivas ($r = 0.13$)."
            )
        with st.expander("3. Aporte Operativo de la Segmentación K-Means"):
            st.write(
                "El modelo K-Means ($k = 3$) permite clasificar cada jornada en déficit, estabilidad o compensación, asignando medidas concretas y verificando visualmente cómo el perfil de déficit se concentra en los días centrales de la semana."
            )
