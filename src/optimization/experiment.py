import csv
import time
from pathlib import Path
from statistics import mean, stdev
import matplotlib.pyplot as plt

from .problem import criar_instancias, avaliar_solucao
from .genetic import algoritmo_genetico
from .swarm import pso_binario
from .immune import clonalg

NUM_EXECUCOES = 10
MAX_AVALIACOES = 3000
SEMENTES = list(range(NUM_EXECUCOES))

PASTA_PROJETO = Path(__file__).resolve().parents[2]
PASTA_TABELAS = PASTA_PROJETO / "results" / "tables"
PASTA_FIGURAS = PASTA_PROJETO / "results" / "figures"

def criar_pastas():
    PASTA_TABELAS.mkdir(parents=True, exist_ok=True)
    PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)

def salvar_csv(caminho, registros):
    if not registros:
        return

    with open(caminho, "w", newline="", encoding="utf-8-sig") as arquivo:
        escritor = csv.DictWriter(
            arquivo,
            fieldnames=list(registros[0].keys()),
            delimiter=";"
        )
        escritor.writeheader()
        escritor.writerows(registros)

def obter_ids_selecionados(solucao, instancia):
    ids = []

    for i in range(len(solucao)):
        if solucao[i] == 1:
            ids.append(str(instancia["itens"][i]["id"]))

    return "|".join(ids)

def referencia_gulosa(instancia):
    itens = instancia["itens"]
    peso_maximo = instancia["peso_maximo"]
    volume_maximo = instancia["volume_maximo"]

    indices = list(range(len(itens)))

    indices.sort(
        key=lambda i: itens[i]["valor"] / (
            itens[i]["peso"] / max(1, peso_maximo)
            + itens[i]["volume"] / max(1, volume_maximo)
        ),
        reverse=True
    )

    solucao = [0] * len(itens)
    peso = 0
    volume = 0

    for i in indices:
        novo_peso = peso + itens[i]["peso"]
        novo_volume = volume + itens[i]["volume"]

        if novo_peso <= peso_maximo and novo_volume <= volume_maximo:
            solucao[i] = 1
            peso = novo_peso
            volume = novo_volume

    dados = avaliar_solucao(solucao, instancia)

    return dados["valor"]

def validar_resultado(resultado, instancia):
    if resultado["solucao"] is None:
        raise ValueError("O algoritmo nao encontrou solucao.")

    dados = avaliar_solucao(resultado["solucao"], instancia)

    if not dados["viavel"]:
        raise ValueError("O algoritmo retornou uma solucao inviavel.")

    if dados["valor"] != resultado["valor"]:
        raise ValueError("O valor retornado nao corresponde a solucao.")

    if dados["peso"] != resultado["peso"]:
        raise ValueError("O peso retornado nao corresponde a solucao.")

    if dados["volume"] != resultado["volume"]:
        raise ValueError("O volume retornado nao corresponde a solucao.")

    if resultado["avaliacoes"] != MAX_AVALIACOES:
        raise ValueError("Quantidade de avaliacoes diferente do orcamento.")

    if len(resultado["historico"]) != MAX_AVALIACOES:
        raise ValueError("Historico de convergencia incompleto.")

    return dados

def gerar_grafico_convergencia(nome_instancia, historicos, referencia):
    plt.figure(figsize=(10, 6))

    for algoritmo, execucoes in historicos.items():
        curva_media = []

        for valores in zip(*execucoes):
            curva_media.append(mean(valores))

        avaliacoes = range(1, len(curva_media) + 1)

        plt.plot(avaliacoes, curva_media, label=algoritmo)

    plt.axhline(
        referencia,
        linestyle="--",
        label="Referencia gulosa"
    )

    plt.title(f"Convergencia dos Algoritmos - Mochila {nome_instancia}")
    plt.xlabel("Avaliacoes da funcao objetivo")
    plt.ylabel("Melhor valor medio encontrado")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    caminho = PASTA_FIGURAS / f"convergencia_{nome_instancia}.png"
    plt.savefig(caminho, dpi=200)
    plt.close()

def executar_experimentos():
    criar_pastas()

    instancias = criar_instancias()

    algoritmos = {
        "AG": algoritmo_genetico,
        "PSO": pso_binario,
        "CLONALG": clonalg
    }

    resultados_execucoes = []
    resultados_resumo = []

    for nome_instancia, instancia in instancias.items():
        print(f"\nInstancia: {nome_instancia}")

        referencia = referencia_gulosa(instancia)
        registros_instancia = []

        historicos = {
            nome: [] for nome in algoritmos
        }

        for nome_algoritmo, funcao in algoritmos.items():
            print(f"\nAlgoritmo: {nome_algoritmo}")

            for semente in SEMENTES:
                inicio = time.perf_counter()

                resultado = funcao(
                    instancia,
                    semente=semente,
                    max_avaliacoes=MAX_AVALIACOES
                )

                tempo = time.perf_counter() - inicio

                dados = validar_resultado(resultado, instancia)

                registro = {
                    "instancia": nome_instancia,
                    "algoritmo": nome_algoritmo,
                    "semente": semente,
                    "valor": dados["valor"],
                    "peso": dados["peso"],
                    "volume": dados["volume"],
                    "excesso_peso": dados["excesso_peso"],
                    "excesso_volume": dados["excesso_volume"],
                    "viavel": dados["viavel"],
                    "itens_selecionados": obter_ids_selecionados(
                        resultado["solucao"], instancia
                    ),
                    "avaliacoes": resultado["avaliacoes"],
                    "tempo_segundos": round(tempo, 6)
                }

                resultados_execucoes.append(registro)
                registros_instancia.append(registro)

                historicos[nome_algoritmo].append(
                    [valor for _, valor in resultado["historico"]]
                )

                print(
                    f"Semente {semente}: "
                    f"valor={dados['valor']} | "
                    f"tempo={tempo:.3f}s | "
                    f"avaliacoes={resultado['avaliacoes']}"
                )

        for nome_algoritmo in algoritmos:
            registros = [
                registro
                for registro in registros_instancia
                if registro["algoritmo"] == nome_algoritmo
            ]

            valores = [registro["valor"] for registro in registros]
            tempos = [registro["tempo_segundos"] for registro in registros]
            avaliacoes = [registro["avaliacoes"] for registro in registros]

            taxa_viabilidade = (
                sum(registro["viavel"] for registro in registros)
                / len(registros)
            ) * 100

            resumo = {
                "instancia": nome_instancia,
                "algoritmo": nome_algoritmo,
                "execucoes": len(registros),
                "melhor_valor": max(valores),
                "media_valor": round(mean(valores), 3),
                "desvio_padrao": round(stdev(valores), 3),
                "taxa_viabilidade_pct": round(taxa_viabilidade, 2),
                "tempo_medio_segundos": round(mean(tempos), 6),
                "avaliacoes_medias": round(mean(avaliacoes), 2),
                "referencia_gulosa": referencia
            }

            resultados_resumo.append(resumo)

        gerar_grafico_convergencia(
            nome_instancia,
            historicos,
            referencia
        )

    salvar_csv(
        PASTA_TABELAS / "resultados_execucoes_mochila.csv",
        resultados_execucoes
    )

    salvar_csv(
        PASTA_TABELAS / "resumo_comparativo_mochila.csv",
        resultados_resumo
    )

    print("\nExperimentos finalizados.")
    print(f"Tabelas: {PASTA_TABELAS}")
    print(f"Graficos: {PASTA_FIGURAS}")

if __name__ == "__main__":
    executar_experimentos()