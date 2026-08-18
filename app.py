import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

st.set_page_config(
    page_title="Predição de Eficiência Energética",
    layout="wide"
)

st.title("Predição de Eficiência Energética")

#carregando a base
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00242/ENB2012_data.xlsx"

df = pd.read_excel(url)

# renomeando as colunas
df.columns = [
    "Compacidade Relativa",
    "Área Superficial",
    "Área das Paredes",
    "Área do Telhado",
    "Altura Total",
    "Orientação",
    "Área Envidraçada",
    "Distribuição da Área Envidraçada",
    "Carga de Aquecimento",
    "Carga de Resfriamento"
]

#mostrando a base
st.subheader("Base de Dados")

st.dataframe(df)

#todo o texto presente na descrição das colunas foi gerado por IA
with st.expander("ⓘ Descrição das variáveis"):
    st.write("""
    **Compacidade Relativa:** indica o quão compacto é o edifício. Quanto maior a compacidade, menor tende a ser a perda de calor.

    **Área Superficial:** área total da superfície externa do edifício.

    **Área das Paredes:** área total das paredes externas.

    **Área do Telhado:** área total do telhado da edificação.

    **Altura Total:** altura do edifício em metros.

    **Orientação:** indica a direção para a qual o edifício está voltado. Os valores possíveis na base são:
    - **2:** Norte;
    - **3:** Leste;
    - **4:** Sul;
    - **5:** Oeste.

    A orientação influencia a incidência de luz solar e, consequentemente, a necessidade de aquecimento e resfriamento.

    **Área Envidraçada:** representa a proporção da área do edifício ocupada por janelas. Os valores possíveis na base são:
    - **0,00:** 0% da área é envidraçada;
    - **0,10:** 10% da área é envidraçada;
    - **0,25:** 25% da área é envidraçada;
    - **0,40:** 40% da área é envidraçada.

    Quanto maior a área envidraçada, maior tende a ser a entrada de luz natural e calor.

    **Distribuição da Área Envidraçada:** indica como as janelas estão distribuídas no edifício. Os valores possíveis na base são:
    - **0:** sem área envidraçada;
    - **1:** distribuição uniforme;
    - **2:** concentração na fachada norte;
    - **3:** concentração na fachada leste;
    - **4:** concentração na fachada sul;
    - **5:** concentração na fachada oeste.
             
    **Carga de Aquecimento (Heating Load):** representa a quantidade de energia necessária para aquecer o edifício até uma temperatura confortável. Essa variável é expressa em kWh/m² e é uma das variáveis alvo da base de dados.

    **Carga de Resfriamento (Cooling Load):** representa a quantidade de energia necessária para resfriar o edifício, mantendo uma temperatura confortável em condições de maior incidência de calor. Assim como a carga de aquecimento, essa variável é expressa em kWh/m² e também pode ser utilizada como variável alvo.
""")


# preparando os dados
X = df.drop(columns=["Carga de Aquecimento", "Carga de Resfriamento"])

alvo = st.selectbox(
    "Escolha a variável alvo",
    ["Carga de Aquecimento", "Carga de Resfriamento"]
)

y = df[alvo]

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# criando o modelo
modelo = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

#treinando o modelo
modelo.fit(X_treino, y_treino)
previsoes = modelo.predict(X_teste)

# calculando as métricas
mae = mean_absolute_error(y_teste, previsoes)
rmse = np.sqrt(mean_squared_error(y_teste, previsoes))
r2 = r2_score(y_teste, previsoes)

st.subheader("Desempenho do Modelo")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("R²", f"{r2:.4f}")

with col2:
    st.metric("MAE", f"{mae:.2f}")

with col3:
    st.metric("RMSE", f"{rmse:.2f}")

st.subheader("Etapa de Previsão")
st.write("Informe abaixo as características do edifício: ")

#criando campos de entrada
comp_relat = st.number_input(
    "1. Compacidade Relativa",
    min_value = float (df["Compacidade Relativa"].min()),
    max_value = float (df["Compacidade Relativa"].max()), 
    value = float (df["Compacidade Relativa"].iloc[0])   
)

area_superficial = st.number_input(
    "Área Superficial",
    min_value=float(df["Área Superficial"].min()),
    max_value=float(df["Área Superficial"].max()),
    value=float(df["Área Superficial"].iloc[0])
)

area_paredes = st.number_input(
    "Área das Paredes",
    min_value=float(df["Área das Paredes"].min()),
    max_value=float(df["Área das Paredes"].max()),
    value=float(df["Área das Paredes"].iloc[0])
)

area_telhado = st.number_input(
    "Área do Telhado",
    min_value=float(df["Área do Telhado"].min()),
    max_value=float(df["Área do Telhado"].max()),
    value=float(df["Área do Telhado"].iloc[0])
)

altura = st.number_input(
    "Altura Total",
    min_value=float(df["Altura Total"].min()),
    max_value=float(df["Altura Total"].max()),
    value=float(df["Altura Total"].iloc[0])
)

orientacao = st.selectbox(
    "Orientação",
    sorted(df["Orientação"].unique()),
    index=0
)

area_envidracada = st.selectbox(
    "Área Envidraçada",
    sorted(df["Área Envidraçada"].unique()),
    index=0
)

dist_area_envidracada = st.selectbox(
    "Distribuição da Área Envidraçada",
    sorted(df["Distribuição da Área Envidraçada"].unique()),
    index=0
)

if st.button("Realizar Previsão"):
        entrada = pd.DataFrame([[
        comp_relat,
        area_superficial,
        area_paredes,
        area_telhado,
        altura,
        orientacao,
        area_envidracada,
        dist_area_envidracada
        ]],
        columns=X.columns)
        
        previsao = modelo.predict(entrada)
        st.success(
            f"Valor previsto para **{alvo}**: **{previsao[0]:.2f} kWh/m²**"
    )