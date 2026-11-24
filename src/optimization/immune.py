import random
from .problem import (
    gerar_solucao_aleatoria,
    reparar_solucao,
    novo_resultado,
    registrar_avaliacao
)

def hipermutar(solucao, taxa_mutacao, rng):
    clone = solucao.copy()

    for i in range(len(clone)):
        if rng.random() < taxa_mutacao:
            clone[i] = 1 - clone[i]

    return clone

def clonalg(
    instancia,
    semente=42,
    max_avaliacoes=3000,
    tamanho_populacao=30,
    num_selecionados=10,
    clones_por_individuo=3,
    taxa_renovacao=0.2
):
    if tamanho_populacao < 2 or max_avaliacoes < tamanho_populacao:
        raise ValueError("Populacao ou orcamento invalido.")

    if num_selecionados < 1 or clones_por_individuo < 1:
        raise ValueError("Parametros de selecao ou clonagem invalidos.")

    if not 0 <= taxa_renovacao < 1:
        raise ValueError("Taxa de renovacao invalida.")

    rng = random.Random(semente)
    resultado = novo_resultado("CLONALG")
    populacao = []

    for _ in range(tamanho_populacao):
        solucao = gerar_solucao_aleatoria(instancia, rng)
        valor = registrar_avaliacao(solucao, instancia, resultado)
        populacao.append((solucao, valor))

    while resultado["avaliacoes"] < max_avaliacoes:
        populacao.sort(key=lambda individuo: individuo[1], reverse=True)
        selecionados = populacao[:num_selecionados]
        novos_clones = []

        for indice, (solucao, _) in enumerate(selecionados):
            taxa_mutacao = 0.05 + (
                0.35 * indice / max(1, len(selecionados) - 1)
            )

            for _ in range(clones_por_individuo):
                if resultado["avaliacoes"] >= max_avaliacoes:
                    break

                clone = hipermutar(solucao, taxa_mutacao, rng)
                clone = reparar_solucao(clone, instancia)

                valor = registrar_avaliacao(clone, instancia, resultado)
                novos_clones.append((clone, valor))

            if resultado["avaliacoes"] >= max_avaliacoes:
                break

        populacao.extend(novos_clones)
        populacao.sort(key=lambda individuo: individuo[1], reverse=True)
        populacao = populacao[:tamanho_populacao]

        quantidade_renovacao = min(
            int(tamanho_populacao * taxa_renovacao),
            tamanho_populacao - 1
        )

        for i in range(quantidade_renovacao):
            if resultado["avaliacoes"] >= max_avaliacoes:
                break

            nova_solucao = gerar_solucao_aleatoria(instancia, rng)
            valor = registrar_avaliacao(
                nova_solucao, instancia, resultado
            )

            populacao[-(i + 1)] = (nova_solucao, valor)

    return resultado