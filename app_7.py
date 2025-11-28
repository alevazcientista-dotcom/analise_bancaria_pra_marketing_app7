
#  BANK Análise para Marketing


# APP STREAMLIT - BANK MARKETING (ABAS + ML, y = sim/não)


import pandas as pd
import numpy as np
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
from PIL import Image
from io import BytesIO

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

sns.set_theme(style="ticks")



# CSS de estilo

def add_css():
    st.markdown(
        """
        <style>
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg,#0B1F3B 0%,#123763 50%,#0B1F3B 100%);
                color: #FFFFFF;
            }
            [data-testid="stSidebar"] h1,
            [data-testid="stSidebar"] h2,
            [data-testid="stSidebar"] h3,
            [data-testid="stSidebar"] label {
                color: #FFFFFF !important;
            }
            .main-title {
                font-size: 34px;
                font-weight: 800;
                color: #123763;
            }
            .sub-title {
                font-size: 18px;
                color: #555;
            }
            .kpi-card {
                background: #f7f9fc;
                padding: 14px;
                border-radius: 10px;
                border: 1px solid #dde2ee;
            }
            .kpi-label {
                font-size: 13px;
                color: #555;
            }
            .kpi-value {
                font-size: 22px;
                font-weight: 700;
                color: #123763;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )



# Funções auxiliares (NOVO cache_data)

@st.cache_data(show_spinner=True)
def load_data(file_data):
    """Lê CSV (sep=';') ou Excel."""
    try:
        return pd.read_csv(file_data, sep=";")
    except Exception:
        return pd.read_excel(file_data)


@st.cache_data
def multiselect_filter(df, col, selected):
    if "all" in selected:
        return df
    return df[df[col].isin(selected)].reset_index(drop=True)


@st.cache_data
def to_excel(df):
    """Converte DataFrame em bytes de Excel."""
    output = BytesIO()
    with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
        df.to_excel(writer, index=False, sheet_name="Dados")
    return output.getvalue()


@st.cache_data
def prepare_ml_data(df_raw):
    """
    Prepara X, y binário para machine learning.
    Suporta y = 'sim', 'não', 'nao', 'yes', 'no', '1', '0'.
    """
    df = df_raw.copy()

    y_str = df["y"].astype(str).str.lower().str.strip()
    mapping = {
        "sim": 1,
        "não": 1,
        "nao": 1,
        "yes": 1,
        "1": 1,
        "no": 0,
        "0": 0,
        "não.": 1,
    }
    y = y_str.map(mapping).fillna(0).astype(int)

    X = df.drop(columns=["y"])
    X_encoded = pd.get_dummies(X, drop_first=True)

    return X_encoded, y, X_encoded.columns


@st.cache_data
def train_model(df_raw):
    """
    Treina RandomForest na base COMPLETA (sem filtros)
    e retorna modelo + métricas + importância das variáveis.
    """
    X, y, feature_names = prepare_ml_data(df_raw)

    if y.nunique() < 2 or len(y) < 100:
        return None, None, None, None, feature_names

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        max_depth=None,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    importances = pd.DataFrame(
        {"feature": feature_names, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)

    return model, acc, cm, importances, feature_names


def compute_kpis(df):
    total = len(df)
    y_norm = (
        df["y"]
        .astype(str)
        .str.lower()
        .str.strip()
        .replace({"yes": "sim", "no": "não", "nao": "não"})
    )
    yes_rate = (y_norm == "sim").mean() * 100
    avg_age = df["age"].mean()
    return total, yes_rate, avg_age


def encode_row_for_model(row, feature_names):
    """
    Recebe uma linha (Series) e devolve X (1xN) com as mesmas colunas do treino.
    """
    row = row.drop(labels=["y"])
    row_df = row.to_frame().T
    row_encoded = pd.get_dummies(row_df, drop_first=True)
    row_encoded = row_encoded.reindex(columns=feature_names, fill_value=0)
    return row_encoded



# APP PRINCIPAL

def main():

    st.set_page_config(
        page_title="Telemarketing Analysis + ML",
        page_icon="telmarketing_icon.png",
        layout="wide",
    )

    add_css()

    # ---------------- Header ----------------
    col_logo, col_title = st.columns([1, 4])
    with col_logo:
        try:
            st.image("telmarketing_icon.png", width=90)
        except Exception:
            st.write("")
    with col_title:
        st.markdown(
            '<div class="main-title">Telemarketing Analysis – Bank Marketing</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="sub-title">Dashboard com filtros, gráficos e modelo de Machine Learning (y = sim / não).</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ---------------- Sidebar ----------------
    try:
        st.sidebar.image("Bank-Branding.jpg")
    except Exception:
        st.sidebar.write("")

    st.sidebar.write("## Suba o arquivo")
    file = st.sidebar.file_uploader(
        "Base de marketing bancário", type=["csv", "xlsx"]
    )

    if file is not None:
        df_raw = load_data(file)
        fonte = "Arquivo enviado pelo usuário"
    else:
        try:
            df_raw = load_data("bank-additional.csv")
            fonte = "Arquivo local: bank-additional.csv"
        except Exception:
            st.warning("Envie o arquivo da base (bank-additional...).")
            st.stop()

    st.sidebar.caption(f"Fonte de dados: {fonte}")

    # Filtros básicos que serão usados em mais de uma aba
    df_filt = df_raw.copy()

    st.sidebar.markdown("### Filtros básicos")

    # Filtro de idade
    min_age = int(df_raw.age.min())
    max_age = int(df_raw.age.max())
    age_range = st.sidebar.slider(
        "Idade", min_value=min_age, max_value=max_age, value=(min_age, max_age), step=1
    )
    df_filt = df_filt.query("age >= @age_range[0] and age <= @age_range[1]")

    # Filtros categóricos
    for col in [
        "job",
        "marital",
        "default",
        "housing",
        "loan",
        "contact",
        "month",
        "day_of_week",
    ]:
        options = df_raw[col].dropna().unique().tolist()
        options.sort()
        options = options + ["all"]
        selected = st.sidebar.multiselect(col.capitalize(), options, ["all"])
        df_filt = multiselect_filter(df_filt, col, selected)

    # ---------------- Abas ----------------
    tab_overview, tab_filtros, tab_graficos, tab_ml = st.tabs(
        ["📊 Overview", "📋 Tabela & Download", "📈 Gráficos", "🤖 Machine Learning"]
    )

    # ---------- TAB OVERVIEW ----------
    with tab_overview:
        st.subheader("Visão geral dos dados filtrados")

        total, yes_rate, avg_age = compute_kpis(df_filt)

        col_k1, col_k2, col_k3 = st.columns(3)
        with col_k1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Total de registros (após filtros)</div>
                    <div class="kpi-value">{total}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_k2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Taxa de aceite (sim)</div>
                    <div class="kpi-value">{yes_rate:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_k3:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Idade média</div>
                    <div class="kpi-value">{avg_age:.1f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.write("### Amostra dos dados filtrados")
        st.dataframe(df_filt.head(20))

    # ---------- TAB TABELA & DOWNLOAD ----------
    with tab_filtros:
        st.subheader("Tabela filtrada completa")
        st.write(f"Número de linhas após filtros: **{len(df_filt)}**")
        st.dataframe(df_filt)

        st.markdown("---")
        st.subheader("Download dos dados filtrados")
        df_xlsx = to_excel(df_filt)
        st.download_button(
            label="📥 Download Excel (dados filtrados)",
            data=df_xlsx,
            file_name="bank_filtered.xlsx",
        )

    # ---------- TAB GRÁFICOS ----------
    with tab_graficos:
        st.subheader("Proporção de aceite – antes x depois dos filtros")

        fig, ax = plt.subplots(1, 2, figsize=(10, 4))

        # Normalizar labels para sim/não
        raw_y_norm = (
            df_raw["y"]
            .astype(str)
            .str.lower()
            .str.strip()
            .replace({"yes": "sim", "no": "não", "nao": "não"})
        )
        filt_y_norm = (
            df_filt["y"]
            .astype(str)
            .str.lower()
            .str.strip()
            .replace({"yes": "sim", "no": "não", "nao": "não"})
        )

        raw_counts = raw_y_norm.value_counts(normalize=True).sort_index() * 100
        filt_counts = filt_y_norm.value_counts(normalize=True).sort_index() * 100

        sns.barplot(x=raw_counts.index, y=raw_counts.values, ax=ax[0])
        ax[0].set_title("Base completa")
        ax[0].set_ylabel("%")

        sns.barplot(x=filt_counts.index, y=filt_counts.values, ax=ax[1])
        ax[1].set_title("Após filtros")
        ax[1].set_ylabel("%")

        st.pyplot(fig)

        st.markdown("---")
        st.subheader("Distribuição de idade (dados filtrados)")
        fig2, ax2 = plt.subplots(figsize=(6, 3))
        sns.histplot(df_filt["age"], bins=20, kde=True, ax=ax2)
        ax2.set_xlabel("Idade")
        ax2.set_ylabel("Contagem")
        st.pyplot(fig2)

    # ---------- TAB MACHINE LEARNING ----------
    with tab_ml:
        st.subheader("Modelo de Machine Learning – previsão de aceite (sim / não)")

        if df_raw["y"].nunique() < 2 or len(df_raw) < 100:
            st.warning(
                "Para treinar o modelo, é preciso ter ao menos duas classes em 'y' (sim e não) "
                "e um número mínimo de registros (ex.: 100). Verifique se a base completa está ok."
            )
        else:
            with st.spinner("Treinando modelo Random Forest na base completa..."):
                model, acc, cm, importances, feature_names = train_model(df_raw)

            if model is None:
                st.error("Não foi possível treinar o modelo com os dados atuais.")
            else:
                col_m1, col_m2 = st.columns([1, 2])

                with col_m1:
                    st.markdown("### Acurácia do modelo")
                    st.metric("Acurácia (teste)", f"{acc:.2%}")

                    st.markdown("### Interpretação")
                    st.write(
                        "- A acurácia indica a porcentagem de previsões corretas.\n"
                        "- Lembre que a base costuma ter muito mais 'não' do que 'sim', então é importante olhar também a matriz de confusão."
                    )

                with col_m2:
                    st.markdown("### Matriz de confusão")
                    cm_df = pd.DataFrame(
                        cm,
                        index=["Real: não", "Real: sim"],
                        columns=["Predito: não", "Predito: sim"],
                    )
                    fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
                    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", ax=ax_cm)
                    st.pyplot(fig_cm)

                st.markdown("---")
                st.markdown("### Importância das variáveis (top 15)")
                top_imp = importances.head(15)

                fig_imp, ax_imp = plt.subplots(figsize=(8, 4))
                sns.barplot(
                    data=top_imp, x="importance", y="feature", ax=ax_imp
                )
                ax_imp.set_xlabel("Importância")
                ax_imp.set_ylabel("Variável")
                st.pyplot(fig_imp)

                st.markdown("---")
                st.markdown("### Simulador de previsão (usando uma linha filtrada)")

                if len(df_filt) == 0:
                    st.info(
                        "Nenhum registro após os filtros. Ajuste os filtros para usar o simulador."
                    )
                else:
                    idx = st.number_input(
                        "Escolha o índice da linha (0 a n-1):",
                        min_value=0,
                        max_value=len(df_filt) - 1,
                        value=0,
                    )

                    row = df_filt.iloc[idx].copy()
                    st.write("Linha selecionada:")
                    st.dataframe(row.to_frame().T)

                    X_row = encode_row_for_model(row, feature_names)
                    prob_sim = model.predict_proba(X_row)[0, 1]
                    pred = model.predict(X_row)[0]

                    st.metric(
                        "Probabilidade prevista de ACEITE (sim)",
                        f"{prob_sim:.1%}",
                    )
                    st.write(
                        f"Classe prevista pelo modelo: **{'sim' if pred == 1 else 'não'}**"
                    )


if __name__ == "__main__":
    main()
