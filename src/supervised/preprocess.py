import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline

colunas_numericas = ["tenure", "MonthlyCharges", "TotalCharges"]

colunas_categoricas = [
    "gender", "SeniorCitizen", "Partner", "Dependents",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod"
]

def carregar_dados(caminho="data/raw/Telecom_Churn.csv"):
    dados = pd.read_csv(caminho)
    dados = dados.drop(columns=["customerID"])
    dados["TotalCharges"] = dados["TotalCharges"].replace(" ", np.nan).astype(float)
    dados["SeniorCitizen"] = dados["SeniorCitizen"].map({0: "No", 1: "Yes"})

    X = dados.drop(columns=["Churn"])
    y = (dados["Churn"] == "Yes").astype(int)
    return X, y

def separar_treino_teste(X, y):
    return train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

def criar_preprocessador(escalonar=True):
    if escalonar:
        pipeline_numerico = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler()
        )
    else:
        pipeline_numerico = make_pipeline(
            SimpleImputer(strategy="median")
        )

    pipeline_categorico = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)
    )

    preprocessador = make_column_transformer(
        (pipeline_numerico, colunas_numericas),
        (pipeline_categorico, colunas_categoricas)
    )
    return preprocessador

def criar_validacao_cruzada():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


