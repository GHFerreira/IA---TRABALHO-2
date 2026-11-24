import random

TIPOS = ["alimento", "eletronico", "material"]

def criar_instancia(nome, quantidade, semente):
    if quantidade < 1:
        raise ValueError("A instancia deve conter pelo menos um item.")

    rng = random.Random(semente)
    itens = []

    for i in range(quantidade):
        item = {
            "id": i + 1,
            "tipo": TIPOS[i % len(TIPOS)],
            "peso": rng.randint(1, 15),
            "volume": rng.randint(1, 12),
            "valor": rng.randint(10, 100)
        }
        itens.append(item)

    peso_total = sum(item["peso"] for item in itens)
    volume_total = sum(item["volume"] for item in itens)

    return {
        "nome": nome,
        "itens": itens,
        "peso_maximo": max(1, int(peso_total * 0.35)),
        "volume_maximo": max(1, int(volume_total * 0.35))
    }

def criar_instancias():
    return {
        "pequena": criar_instancia("pequena", 10, 10),
        "media": criar_instancia("media", 30, 20),
        "grande": criar_instancia("grande", 60, 30)
    }

def avaliar_solucao(solucao, instancia):
    itens = instancia["itens"]

    if len(solucao) != len(itens):
        raise ValueError("Tamanho de solucao invalido.")

    if any(bit not in (0, 1) for bit in solucao):
        raise ValueError("A solucao deve conter apenas 0 e 1.")

    valor = 0
    peso = 0
    volume = 0

    for i in range(len(itens)):
        if solucao[i] == 1:
            valor += itens[i]["valor"]
            peso += itens[i]["peso"]
            volume += itens[i]["volume"]

    excesso_peso = max(0, peso - instancia["peso_maximo"])
    excesso_volume = max(0, volume - instancia["volume_maximo"])

    viavel = excesso_peso == 0 and excesso_volume == 0

    return {
        "valor": valor,
        "peso": peso,
        "volume": volume,
        "excesso_peso": excesso_peso,
        "excesso_volume": excesso_volume,
        "viavel": viavel
    }

def reparar_solucao(solucao, instancia):
    solucao = solucao.copy()
    itens = instancia["itens"]

    peso = sum(itens[i]["peso"] for i in range(len(itens)) if solucao[i] == 1)
    volume = sum(itens[i]["volume"] for i in range(len(itens)) if solucao[i] == 1)

    peso_maximo = instancia["peso_maximo"]
    volume_maximo = instancia["volume_maximo"]

    if peso_maximo < 0 or volume_maximo < 0:
        raise ValueError("As capacidades nao podem ser negativas.")

    while peso > peso_maximo or volume > volume_maximo:
        selecionados = [i for i in range(len(itens)) if solucao[i] == 1]

        pior = min(
            selecionados,
            key=lambda i: itens[i]["valor"] / (
                itens[i]["peso"] / max(1, peso_maximo)
                + itens[i]["volume"] / max(1, volume_maximo)
            )
        )

        solucao[pior] = 0
        peso -= itens[pior]["peso"]
        volume -= itens[pior]["volume"]

    return solucao

def gerar_solucao_aleatoria(instancia, rng):
    quantidade = len(instancia["itens"])
    solucao = [rng.randint(0, 1) for _ in range(quantidade)]

    return reparar_solucao(solucao, instancia)

def novo_resultado(nome_algoritmo):
    return {
        "algoritmo": nome_algoritmo,
        "solucao": None,
        "valor": -1,
        "peso": 0,
        "volume": 0,
        "viavel": False,
        "avaliacoes": 0,
        "historico": []
    }

def registrar_avaliacao(solucao, instancia, resultado):
    dados = avaliar_solucao(solucao, instancia)

    if not dados["viavel"]:
        raise ValueError("O algoritmo gerou uma solucao inviavel.")

    resultado["avaliacoes"] += 1

    if dados["valor"] > resultado["valor"]:
        resultado["solucao"] = solucao.copy()
        resultado["valor"] = dados["valor"]
        resultado["peso"] = dados["peso"]
        resultado["volume"] = dados["volume"]
        resultado["viavel"] = True

    resultado["historico"].append(
        (resultado["avaliacoes"], resultado["valor"])
    )

    return dados["valor"]