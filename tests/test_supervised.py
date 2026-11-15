import sys
from pathlib import Path

import numpy as np
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.supervised.preprocess import (
    carregar_dados,
    separar_treino_teste,
    criar_preprocessador,
)
from src.supervised.train_models import criar_modelos_e_grades
from src.supervised.evaluate import avaliar


def test_carregar_dados():
    X, y = carregar_dados()

    assert X.shape == (7043, 19)
    assert "customerID" not in X.columns
    assert "Churn" not in X.columns
    assert X["TotalCharges"].dtype == float
    assert X["TotalCharges"].isna().sum() == 11
    assert set(y.unique()) == {0, 1}


def test_separar_treino_teste_estratificado():
    X, y = carregar_dados()
    X_train, X_test, y_train, y_test = separar_treino_teste(X, y)

    assert len(X_train) == 5634
    assert len(X_test) == 1409
    assert abs(y_train.mean() - y_test.mean()) < 0.005


def test_preprocessador_sem_nulos_e_dimensoes():
    X, y = carregar_dados()
    X_train, X_test, y_train, y_test = separar_treino_teste(X, y)

    prep = criar_preprocessador(escalonar=True)
    X_train_proc = prep.fit_transform(X_train)
    X_test_proc = prep.transform(X_test)

    assert X_train_proc.shape == (5634, 40)
    assert X_test_proc.shape == (1409, 40)
    assert np.isnan(X_train_proc).sum() == 0
    assert np.isnan(X_test_proc).sum() == 0


def test_preprocessador_com_e_sem_escalonamento():
    X, y = carregar_dados()
    X_train, X_test, y_train, y_test = separar_treino_teste(X, y)

    prep_com_escala = criar_preprocessador(escalonar=True)
    X_com_escala = prep_com_escala.fit_transform(X_train)

    prep_sem_escala = criar_preprocessador(escalonar=False)
    X_sem_escala = prep_sem_escala.fit_transform(X_train)

    assert np.allclose(X_com_escala[:, :3].mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(X_com_escala[:, :3].std(axis=0), 1.0, atol=1e-9)
    assert X_sem_escala[:, 0].max() == 72.0


def test_criar_modelos_e_grades():
    configuracoes = criar_modelos_e_grades()
    nomes_esperados = ["Decision Tree", "KNN", "SVM", "Random Forest", "AdaBoost"]

    assert list(configuracoes.keys()) == nomes_esperados
    for nome, (pipeline, grade) in configuracoes.items():
        assert isinstance(pipeline, Pipeline)
        assert isinstance(grade, dict)
        assert len(grade) > 0


def test_class_weight_balanced():
    configuracoes = criar_modelos_e_grades(class_weight="balanced")

    assert configuracoes["Decision Tree"][0].named_steps["decisiontreeclassifier"].class_weight == "balanced"
    assert configuracoes["SVM"][0].named_steps["svc"].class_weight == "balanced"
    assert configuracoes["Random Forest"][0].named_steps["randomforestclassifier"].class_weight == "balanced"
    assert configuracoes["AdaBoost"][0].named_steps["adaboostclassifier"].estimator.class_weight == "balanced"


def test_avaliar_retorna_metricas_validas():
    X, y = carregar_dados()
    X_train, X_test, y_train, y_test = separar_treino_teste(X, y)

    configuracoes = criar_modelos_e_grades()
    model_dt = configuracoes["Decision Tree"][0]
    model_svm = configuracoes["SVM"][0]

    model_dt.fit(X_train.iloc[:200], y_train.iloc[:200])
    model_svm.fit(X_train.iloc[:200], y_train.iloc[:200])

    chaves_metricas = [
        "Accuracy",
        "Precision_Macro",
        "Recall_Macro",
        "F1_Macro",
        "ROC_AUC",
        "Recall_Yes",
        "Precision_Yes",
    ]

    for nome, modelo in [("Decision Tree", model_dt), ("SVM", model_svm)]:
        resultado = avaliar(nome, modelo, X_test.iloc[:100], y_test.iloc[:100])
        assert resultado["Modelo"] == nome
        for chave in chaves_metricas:
            assert 0.0 <= resultado[chave] <= 1.0


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
