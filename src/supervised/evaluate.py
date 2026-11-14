from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from sklearn.tree import plot_tree

try:
    from src.supervised.preprocess import (
        carregar_dados,
        separar_treino_teste,
        criar_validacao_cruzada,
    )
    from src.supervised.train_models import treinar_modelos, comparar_escalonamento
except ModuleNotFoundError:
    from preprocess import (
        carregar_dados,
        separar_treino_teste,
        criar_validacao_cruzada,
    )
    from train_models import treinar_modelos, comparar_escalonamento


def avaliar(nome, modelo, X_test, y_test):
    y_pred = modelo.predict(X_test)
    if nome == "SVM":
        y_score = modelo.decision_function(X_test)
    else:
        y_score = modelo.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average="macro")
    rec_macro = recall_score(y_test, y_pred, average="macro")
    f1_macro = f1_score(y_test, y_pred, average="macro")
    auc = roc_auc_score(y_test, y_score)
    rec_yes = recall_score(y_test, y_pred, pos_label=1)
    prec_yes = precision_score(y_test, y_pred, pos_label=1)
    matriz = confusion_matrix(y_test, y_pred)

    print(f"\n {nome} \n")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision Macro: {prec_macro:.4f}")
    print(f"Recall Macro: {rec_macro:.4f}")
    print(f"F1-Score Macro: {f1_macro:.4f}")
    print(f"ROC-AUC: {auc:.4f}")
    print(f"Recall (Churn=Yes): {rec_yes:.4f}")
    print(f"Confusion Matrix:\n{matriz}")

    return {
        "Modelo": nome,
        "Accuracy": round(acc, 4),
        "Precision_Macro": round(prec_macro, 4),
        "Recall_Macro": round(rec_macro, 4),
        "F1_Macro": round(f1_macro, 4),
        "ROC_AUC": round(auc, 4),
        "Recall_Yes": round(rec_yes, 4),
        "Precision_Yes": round(prec_yes, 4),
    }


def avaliar_todos(modelos, X_test, y_test):
    resultados = []
    for nome, modelo in modelos.items():
        resultados.append(avaliar(nome, modelo, X_test, y_test))
    return pd.DataFrame(resultados)


def salvar_tabela(df, nome_arquivo, pasta_tabelas="results/tables"):
    pasta = Path(pasta_tabelas)
    pasta.mkdir(parents=True, exist_ok=True)
    df.to_csv(pasta / f"{nome_arquivo}.csv", index=False)
    df.to_markdown(pasta / f"{nome_arquivo}.md", index=False)


def plotar_matrizes_confusao(modelos, X_test, y_test, caminho="results/figures/matrizes_confusao.png"):
    fig, eixos = plt.subplots(2, 3, figsize=(15, 9))
    eixos = eixos.ravel()

    for idx, (nome, modelo) in enumerate(modelos.items()):
        y_pred = modelo.predict(X_test)
        matriz = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=["No", "Yes"])
        disp.plot(ax=eixos[idx], cmap="Blues", colorbar=False)
        eixos[idx].set_title(nome, fontsize=11, fontweight="bold")
        eixos[idx].set_xlabel("Predito")
        eixos[idx].set_ylabel("Real")

    eixos[-1].axis("off")
    plt.suptitle("Matrizes de Confusão no Conjunto de Teste (1.409 clientes)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close()


def plotar_arvore_decisao(modelo_dt, caminho="results/figures/arvore_decisao.png"):
    preprocessador = modelo_dt.named_steps["columntransformer"]
    arvore = modelo_dt.named_steps["decisiontreeclassifier"]

    nomes_brutos = preprocessador.get_feature_names_out()
    nomes_limpos = [n.split("__", 1)[1] for n in nomes_brutos]

    plt.figure(figsize=(20, 10))
    plot_tree(
        arvore,
        max_depth=3,
        feature_names=nomes_limpos,
        class_names=["No", "Yes"],
        filled=True,
        rounded=True,
        fontsize=9,
    )
    plt.title("Árvore de Decisão (3 primeiros níveis)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close()


def plotar_comparacao_modelos(df_teste, caminho="results/figures/comparacao_modelos.png"):
    metricas = ["Accuracy", "F1_Macro", "ROC_AUC"]
    eixo = df_teste.set_index("Modelo")[metricas].plot(kind="bar", figsize=(10, 6), rot=15)
    eixo.set_title("Comparação de Desempenho no Conjunto de Teste", fontsize=13, fontweight="bold")
    eixo.set_ylabel("Pontuação")
    eixo.set_ylim(0, 1.0)
    eixo.legend(["Accuracy", "F1 Macro", "ROC-AUC"])
    eixo.grid(axis="y", linestyle="--", alpha=0.5)

    for barra in eixo.containers:
        eixo.bar_label(barra, fmt="%.3f", fontsize=8, padding=2)

    plt.tight_layout()
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close()


def plotar_comparacao_balanceamento(df_bal, caminho="results/figures/comparacao_balanceamento.png"):
    modelos_peso = ["Decision Tree", "SVM", "Random Forest", "AdaBoost"]
    df_filtrado = df_bal[df_bal["Modelo"].isin(modelos_peso)]

    fig, eixos = plt.subplots(1, 2, figsize=(13, 5))

    pivote_f1 = df_filtrado.pivot(index="Modelo", columns="Balanceamento", values="F1_Macro")
    pivote_f1.plot(kind="bar", ax=eixos[0], rot=15)
    eixos[0].set_title("Impacto do Balanceamento no F1-Score Macro", fontweight="bold")
    eixos[0].set_ylabel("F1-Score Macro")
    eixos[0].set_ylim(0, 1.0)
    eixos[0].grid(axis="y", linestyle="--", alpha=0.5)
    for barra in eixos[0].containers:
        eixos[0].bar_label(barra, fmt="%.3f", fontsize=8, padding=2)

    pivote_rec = df_filtrado.pivot(index="Modelo", columns="Balanceamento", values="Recall_Yes")
    pivote_rec.plot(kind="bar", ax=eixos[1], rot=15)
    eixos[1].set_title("Impacto do Balanceamento no Recall (Churn = Yes)", fontweight="bold")
    eixos[1].set_ylabel("Recall (Classe Yes)")
    eixos[1].set_ylim(0, 1.0)
    eixos[1].grid(axis="y", linestyle="--", alpha=0.5)
    for barra in eixos[1].containers:
        eixos[1].bar_label(barra, fmt="%.3f", fontsize=8, padding=2)

    plt.tight_layout()
    plt.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    Path("results/figures").mkdir(parents=True, exist_ok=True)
    Path("results/tables").mkdir(parents=True, exist_ok=True)

    X, y = carregar_dados()
    X_train, X_test, y_train, y_test = separar_treino_teste(X, y)
    cv = criar_validacao_cruzada()

    print("1. TREINAMENTO E VALIDAÇÃO CRUZADA (class_weight=None):", flush=True)
    modelos, tabela_cv = treinar_modelos(X_train, y_train, cv, escalonar=True, class_weight=None)
    salvar_tabela(tabela_cv, "resultados_validacao_cruzada")

    print("\n2. AVALIAÇÃO FINAL NO CONJUNTO DE TESTE:", flush=True)
    tabela_teste = avaliar_todos(modelos, X_test, y_test)
    salvar_tabela(tabela_teste, "resultados_teste")

    print("\n3. COMPARAÇÃO DE ESCALONAMENTO (KNN e SVM):", flush=True)
    tabela_escala = comparar_escalonamento(X_train, y_train, cv)
    salvar_tabela(tabela_escala, "comparacao_escalonamento")
    print(tabela_escala.to_string(index=False))

    print("\n4. COMPARAÇÃO DE BALANCEAMENTO (class_weight='balanced'):", flush=True)
    modelos_peso = ["Decision Tree", "SVM", "Random Forest", "AdaBoost"]
    modelos_bal, _ = treinar_modelos(
        X_train, y_train, cv, escalonar=True, class_weight="balanced", modelos_selecionados=modelos_peso
    )
    tabela_teste_bal = avaliar_todos(modelos_bal, X_test, y_test)

    tabela_teste_copy = tabela_teste[tabela_teste["Modelo"].isin(modelos_peso)].copy()
    tabela_teste_copy["Balanceamento"] = "Original (None)"
    tabela_teste_bal["Balanceamento"] = "Ponderado (balanced)"

    tabela_bal = pd.concat([tabela_teste_copy, tabela_teste_bal], ignore_index=True)
    salvar_tabela(tabela_bal, "comparacao_balanceamento")

    plotar_matrizes_confusao(modelos, X_test, y_test)
    plotar_arvore_decisao(modelos["Decision Tree"])
    plotar_comparacao_modelos(tabela_teste)
    plotar_comparacao_balanceamento(tabela_bal)

    print("\nExecução concluída! Tabelas e figuras salvas em results/.")


