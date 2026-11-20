import random

from .problem import (
    gerar_solucao_aleatoria,
    reparar_solucao,
    novo_resultado,
    registrar_avaliacao
)

def selecionar_torneio(populacao, rng):
    candidatos = rng.sample(populacao, min(3, len(populacao)))
    vencedor = max(candidatos, key=lambda individuo: individuo[1])

    return vencedor[0].copy()

def cruzar(pai1, pai2, rng):
    ponto = rng.randint(1, len(pai1) - 1)
    filho = pai1[:ponto] + pai2[ponto:]

    return filho

def mutar(solucao, taxa_mutacao, rng):
    filho = solucao.copy()

    for i in range(len(filho)):
        if rng.random() < taxa_mutacao:
            filho[i] = 1 - filho[i]

    return filho

def algoritmo_genetico(
    instancia,
    semente=42,
    max_avaliacoes=3000,
    tamanho_populacao=30,
    taxa_cruzamento=0.8,
    taxa_mutacao=0.05,
    elitismo=2
):
    if tamanho_populacao < 4 or not 0 < elitismo < tamanho_populacao:
        raise ValueError("Parametros de populacao ou elitismo invalidos.")

    if max_avaliacoes < tamanho_populacao:
        raise ValueError("Orcamento menor que a populacao inicial.")

    rng = random.Random(semente)
    resultado = novo_resultado("AG")
    populacao = []

    for _ in range(tamanho_populacao):
        solucao = gerar_solucao_aleatoria(instancia, rng)
        valor = registrar_avaliacao(solucao, instancia, resultado)
        populacao.append((solucao, valor))

    while resultado["avaliacoes"] < max_avaliacoes:
        populacao.sort(key=lambda individuo: individuo[1], reverse=True)
        nova_populacao = populacao[:elitismo]

        while (
            len(nova_populacao) < tamanho_populacao
            and resultado["avaliacoes"] < max_avaliacoes
        ):
            pai1 = selecionar_torneio(populacao, rng)
            pai2 = selecionar_torneio(populacao, rng)

            if rng.random() < taxa_cruzamento:
                filho = cruzar(pai1, pai2, rng)
            else:
                filho = pai1.copy()

            filho = mutar(filho, taxa_mutacao, rng)
            filho = reparar_solucao(filho, instancia)

            valor = registrar_avaliacao(filho, instancia, resultado)
            nova_populacao.append((filho, valor))

        populacao = nova_populacao

    return resultado