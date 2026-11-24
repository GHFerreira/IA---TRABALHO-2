import math
import random

from .problem import (
    gerar_solucao_aleatoria,
    reparar_solucao,
    novo_resultado,
    registrar_avaliacao
)

def sigmoid(valor):
    return 1 / (1 + math.exp(-valor))

def pso_binario(
    instancia,
    semente=42,
    max_avaliacoes=3000,
    num_particulas=30,
    inercia=0.7,
    c1=1.5,
    c2=1.5
):
    if num_particulas < 2 or max_avaliacoes < num_particulas:
        raise ValueError("Quantidade de particulas ou orcamento invalido.")

    rng = random.Random(semente)
    resultado = novo_resultado("PSO")
    quantidade = len(instancia["itens"])

    particulas = []
    velocidades = []
    melhores_pessoais = []

    for _ in range(num_particulas):
        posicao = gerar_solucao_aleatoria(instancia, rng)
        velocidade = [rng.uniform(-1, 1) for _ in range(quantidade)]

        valor = registrar_avaliacao(posicao, instancia, resultado)

        particulas.append(posicao)
        velocidades.append(velocidade)
        melhores_pessoais.append((posicao.copy(), valor))

    while resultado["avaliacoes"] < max_avaliacoes:
        for i in range(num_particulas):
            if resultado["avaliacoes"] >= max_avaliacoes:
                break

            melhor_global = resultado["solucao"]

            for j in range(quantidade):
                r1 = rng.random()
                r2 = rng.random()

                velocidade = (
                    inercia * velocidades[i][j]
                    + c1 * r1 * (melhores_pessoais[i][0][j] - particulas[i][j])
                    + c2 * r2 * (melhor_global[j] - particulas[i][j])
                )

                velocidade = max(-4, min(4, velocidade))
                velocidades[i][j] = velocidade

                probabilidade = sigmoid(velocidade)
                particulas[i][j] = (
                    1 if rng.random() < probabilidade else 0
                )

            particulas[i] = reparar_solucao(particulas[i], instancia)

            valor = registrar_avaliacao(
                particulas[i], instancia, resultado
            )

            if valor > melhores_pessoais[i][1]:
                melhores_pessoais[i] = (particulas[i].copy(), valor)

    return resultado