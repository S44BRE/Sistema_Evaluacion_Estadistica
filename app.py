import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# configuracion de la pagina
st.set_page_config(page_title="Sistema de analisis", layout="wide")
st.title("Sistema de analisis estadistico para evaluacion academica")

# carga de la base de datos
st.sidebar.header("Carga de datos")
archivo_subido = st.sidebar.file_uploader("Sube tu archivo CSV", type="csv")

if archivo_subido is not None:
    df_crudo = pd.read_csv(archivo_subido)

    # traductor automatico de horas texto a horas numericas
    if 'Horas_Estudio' in df_crudo.columns:
        mapeo_horas = {
            'Menos de 1 hora': 0.5,
            '1 a 2 horas': 1.5,
            '3 a 4 horas': 3.5,
            '5 a 6 horas': 5.5,
            'Más de 6 horas': 7.0,
            'Mas de 6 horas': 7.0
        }
        df_crudo['Horas_Estudio'] = df_crudo['Horas_Estudio'].replace(mapeo_horas)
        # forzar a que la columna se convierta en numero matematico
        df_crudo['Horas_Estudio'] = pd.to_numeric(df_crudo['Horas_Estudio'], errors='coerce')

    # traductor automatico para que la prueba t reconozca a los grupos
    if 'Trabaja' in df_crudo.columns:
        df_crudo['Trabaja'] = df_crudo['Trabaja'].replace({'Trabaja': 'Si', 'No trabaja': 'No'})

    # asegurar que el promedio se lea como numero
    if 'Promedio' in df_crudo.columns:
        df_crudo['Promedio'] = pd.to_numeric(df_crudo['Promedio'], errors='coerce')

    st.sidebar.success("Base de datos cargada.")
else:
    st.sidebar.warning("Actualmente se estan usando datos generados de prueba.")
    # generar datos de prueba si no hay archivo
    np.random.seed(42)
    n = 200
    df_crudo = pd.DataFrame({
        'ID': range(1, n + 1),
        'Trabaja': np.random.choice(['Si', 'No'], n, p=[0.4, 0.6]),
        'Asistencia': np.random.uniform(50, 100, n),
        'Horas_Estudio': np.random.uniform(2, 20, n),
        'Uso_Plataformas': np.random.uniform(10, 50, n)
    })
    promedios = []
    for index, row in df_crudo.iterrows():
        base = 70 + (row['Horas_Estudio'] * 0.5) + (row['Asistencia'] * 0.1)
        if row['Trabaja'] == 'Si':
            base -= np.random.uniform(5, 10)
        else:
            base += np.random.uniform(0, 5)
        promedios.append(np.clip(base, 0, 100) if np.random.rand() > 0.05 else np.nan)
    df_crudo['Promedio'] = promedios

# limpieza y clasificacion automatica
df = df_crudo.dropna(subset=['Promedio']).copy()
df['Riesgo'] = pd.cut(df['Promedio'], bins=[0, 69.9, 85, 100], labels=['En riesgo', 'Medio', 'Alto rendimiento'])

# seccion 1 analisis descriptivo
st.header("Analisis descriptivo")
col1, col2, col3 = st.columns(3)
col1.metric("Alumnos analizados", len(df))
col2.metric("Promedio general", f"{df['Promedio'].mean():.2f}")
col3.metric("Varianza", f"{df['Promedio'].var():.2f}")
st.dataframe(df.head())

# seccion 2 graficas
st.header("Visualizacion y patrones")
col_graf1, col_graf2 = st.columns(2)

with col_graf1:
    st.subheader("1. Histograma de calificaciones")
    fig1, ax1 = plt.subplots()
    sns.histplot(df['Promedio'], bins=15, kde=True, ax=ax1, color='skyblue')
    # ajuste textos para que se lean bien en espanol
    ax1.set_ylabel("Cantidad de alumnos")
    ax1.set_xlabel("Promedio final")
    st.pyplot(fig1)

    st.subheader("3. Boxplot: rendimiento por empleo")
    fig3, ax3 = plt.subplots()
    sns.boxplot(x='Trabaja', y='Promedio', data=df, ax=ax3, palette="pastel")
    ax3.set_ylabel("Promedio")
    ax3.set_xlabel("Situacion laboral")
    st.pyplot(fig3)

with col_graf2:
    st.subheader("2. Regresion lineal: prediccion de rendimiento")
    st.write("Tendencia: Impacto de las horas de estudio en el promedio final.")
    fig2, ax2 = plt.subplots()
    sns.regplot(x='Horas_Estudio', y='Promedio', data=df, ax=ax2, scatter_kws={'alpha': 0.5}, line_kws={"color": "red"})
    ax2.set_ylabel("Promedio")
    ax2.set_xlabel("Horas de estudio")
    st.pyplot(fig2)

# seccion 3: inferencia estadistica
st.header("Analisis inferencial y validacion")
st.write("**Hipotesis a validar ($H_1$):** Los estudiantes que trabajan tienen menor promedio.")

trabajan = df[df['Trabaja'] == 'Si']['Promedio']
no_trabajan = df[df['Trabaja'] == 'No']['Promedio']

t_stat, p_value = stats.ttest_ind(trabajan, no_trabajan, alternative='less')

st.write(f"- Promedio de los que trabajan: {trabajan.mean():.2f}")
st.write(f"- Promedio de los que no trabajan: {no_trabajan.mean():.2f}")
st.write(f"- Valor p (probabilidad): {p_value:.5f}")

if p_value < 0.05:
    st.success(
        "Conclusion: Se rechaza la hipotesis nula. Hay evidencia de que el empleo afecta negativamente el promedio.")
else:
    st.warning(
        "Conclusion: No hay suficiente evidencia estadistica en esta muestra para afirmar que el empleo afecta el promedio.")

# seccion 4: descarga
st.header("Exportacion de reporte")
st.write("Generacion de alertas: Los alumnos marcados como 'En riesgo' en el archivo requieren apoyo academico.")
csv = df.to_csv(index=False).encode('utf-8')
st.download_button(label="Descargar CSV analizado", data=csv, file_name='reporte_final.csv', mime='text/csv')