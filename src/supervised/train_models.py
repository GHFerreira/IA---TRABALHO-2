import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier

try:
    from src.supervised.preprocess import (
        carregar_dados,
        separar_treino_teste,
        criar_preprocessador,
        criar_validacao_cruzada,
    )
except ModuleNotFoundError:
    from preprocess import (
        carregar_dados,
        separar_treino_teste,
        criar_preprocessador,
        criar_validacao_cruzada,
    )

metricas_cv = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
    "roc_auc": "roc_auc",
}


def criar_modelos_e_grades(escalonar=True, class_weight=None):
    prep = criar_preprocessador(escalonar=escalonar)

    model_dt = make_pipeline(
        prep,
        DecisionTreeClassifier(random_state=42, class_weight=class_weight),
    )
    grade_dt = {
        "decisiontreeclassifier__criterion": ["gini", "entropy"],
        "decisiontreeclassifier__max_depth": [3, 5, 8, None],
        "decisiontreeclassifier__min_samples_split": [2, 10, 20],
        "decisiontreeclassifier__min_samples_leaf": [1, 5, 10],
    }

    model_knn = make_pipeline(
        prep,
        KNeighborsClassifier(),
    )
    grade_knn = {
        "kneighborsclassifier__n_neighbors": [3, 5, 11, 21],
        "kneighborsclassifier__weights": ["uniform", "distance"],
        "kneighborsclassifier__metric": ["euclidean", "manhattan"],
    }

    model_svm = make_pipeline(
        prep,
        SVC(random_state=42, class_weight=class_weight),
    )
    grade_svm = {
        "svc__kernel": ["linear", "rbf"],
        "svc__C": [0.1, 1.0, 10.0],
        "svc__gamma": ["scale", "auto"],
    }

    model_rf = make_pipeline(
        prep,
        RandomForestClassifier(random_state=42, class_weight=class_weight),
    )
    grade_rf = {
        "randomforestclassifier__n_estimators": [100, 200],
        "randomforestclassifier__max_depth": [5, 10, None],
        "randomforestclassifier__max_features": ["sqrt", "log2"],
    }

    estimador_base_ab = DecisionTreeClassifier(
        max_depth=1, random_state=42, class_weight=class_weight
    )
    model_ab = make_pipeline(
        prep,
        AdaBoostClassifier(estimator=estimador_base_ab, random_state=42),
    )
    grade_ab = {
        "adaboostclassifier__n_estimators": [50, 100, 200],
        "adaboostclassifier__learning_rate": [0.1, 0.5, 1.0],
    }

    configuracoes = {
        "Decision Tree": (model_dt, grade_dt),
        "KNN": (model_knn, grade_knn),
        "SVM": (model_svm, grade_svm),
        "Random Forest": (model_rf, grade_rf),
        "AdaBoost": (model_ab, grade_ab),
    }
    return configuracoes


def treinar_modelos(X_train, y_train, cv, escalonar=True, class_weight=None, modelos_selecionados=None):
    configuracoes = criar_modelos_e_grades(
        escalonar=escalonar, class_weight=class_weight
    )
    melhores_modelos = {}
    linhas_cv = []

    for nome, (pipeline, grade) in configuracoes.items():
        if modelos_selecionados is not None and nome not in modelos_selecionados:
            continue
        print(f"Treinando {nome} (class_weight={class_weight})...", flush=True)
        busca = GridSearchCV(
            estimator=pipeline,
            param_grid=grade,
            cv=cv,
            scoring=metricas_cv,
            refit="f1_macro",
            n_jobs=-1,
        )
        busca.fit(X_train, y_train)

        melhores_modelos[nome] = busca.best_estimator_
        idx = busca.best_index_
        res = busca.cv_results_

        parametros_limpos = {
            k.split("__", 1)[1]: v for k, v in busca.best_params_.items()
        }

        linhas_cv.append({
            "Modelo": nome,
            "Melhores_Hiperparametros": str(parametros_limpos),
            "Accuracy_CV": f"{res['mean_test_accuracy'][idx]:.4f} ± {res['std_test_accuracy'][idx]:.4f}",
            "Precision_Macro_CV": f"{res['mean_test_precision_macro'][idx]:.4f} ± {res['std_test_precision_macro'][idx]:.4f}",
            "Recall_Macro_CV": f"{res['mean_test_recall_macro'][idx]:.4f} ± {res['std_test_recall_macro'][idx]:.4f}",
            "F1_Macro_CV": f"{res['mean_test_f1_macro'][idx]:.4f} ± {res['std_test_f1_macro'][idx]:.4f}",
            "ROC_AUC_CV": f"{res['mean_test_roc_auc'][idx]:.4f} ± {res['std_test_roc_auc'][idx]:.4f}",
        })

    tabela_cv = pd.DataFrame(linhas_cv)
    return melhores_modelos, tabela_cv


def comparar_escalonamento(X_train, y_train, cv):
    resultados = []

    for escalonar in [True, False]:
        rotulo_escala = "Com StandardScaler" if escalonar else "Sem Escalonamento"
        prep = criar_preprocessador(escalonar=escalonar)

        modelos_teste = {
            "KNN": make_pipeline(prep, KNeighborsClassifier(n_neighbors=5)),
            "SVM": make_pipeline(prep, SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42)),
        }

        for nome, pipeline in modelos_teste.items():
            print(f"Testando {nome} ({rotulo_escala})...", flush=True)
            res = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring=["accuracy", "f1_macro", "roc_auc"],
                n_jobs=-1,
            )

            resultados.append({
                "Modelo": nome,
                "Escalonamento": rotulo_escala,
                "Accuracy_CV": round(res["test_accuracy"].mean(), 4),
                "F1_Macro_CV": round(res["test_f1_macro"].mean(), 4),
                "ROC_AUC_CV": round(res["test_roc_auc"].mean(), 4),
            })

    return pd.DataFrame(resultados)


if __name__ == "__main__":
    X, y = carregar_dados()
    X_train, X_test, y_train, y_test = separar_treino_teste(X, y)
    cv = criar_validacao_cruzada()

    modelos, tabela_cv = treinar_modelos(X_train, y_train, cv)
    print("\nResumo da Validação Cruzada:")
    print(tabela_cv.to_string(index=False))


