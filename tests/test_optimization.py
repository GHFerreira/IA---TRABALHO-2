import unittest
from itertools import product
from unittest.mock import patch

from src.optimization.problem import (
    criar_instancia,
    criar_instancias,
    avaliar_solucao,
    reparar_solucao
)

from src.optimization.genetic import algoritmo_genetico
from src.optimization.swarm import pso_binario
from src.optimization.immune import clonalg
from src.optimization.experiment import obter_ids_selecionados

class TestOptimization(unittest.TestCase):
    def setUp(self):
        self.instancia = criar_instancias()["pequena"]
        self.algoritmos = [
            algoritmo_genetico,
            pso_binario,
            clonalg
        ]

    def criar_instancia_controle(self):
        return {
            "nome": "controle",
            "itens": [
                {"id": 1, "tipo": "alimento", "peso": 4, "volume": 1, "valor": 15},
                {"id": 2, "tipo": "material", "peso": 1, "volume": 4, "valor": 12},
                {"id": 3, "tipo": "eletronico", "peso": 1, "volume": 1, "valor": 6}
            ],
            "peso_maximo": 5,
            "volume_maximo": 5
        }

    def test_instancia(self):
        self.assertEqual(len(self.instancia["itens"]), 10)
        self.assertGreater(self.instancia["peso_maximo"], 0)
        self.assertGreater(self.instancia["volume_maximo"], 0)

    def test_instancia_sem_itens(self):
        with self.assertRaises(ValueError):
            criar_instancia("vazia", 0, 42)

    def test_avaliacao(self):
        solucao = [0] * 10
        dados = avaliar_solucao(solucao, self.instancia)

        self.assertEqual(dados["valor"], 0)
        self.assertEqual(dados["peso"], 0)
        self.assertEqual(dados["volume"], 0)
        self.assertEqual(dados["excesso_peso"], 0)
        self.assertEqual(dados["excesso_volume"], 0)
        self.assertTrue(dados["viavel"])

    def test_solucao_invalida(self):
        solucao = [1] * 10
        dados = avaliar_solucao(solucao, self.instancia)

        self.assertFalse(dados["viavel"])

        solucao_reparada = reparar_solucao(
            solucao, self.instancia
        )

        dados_reparados = avaliar_solucao(
            solucao_reparada, self.instancia
        )

        self.assertTrue(dados_reparados["viavel"])
        self.assertEqual(dados_reparados["excesso_peso"], 0)
        self.assertEqual(dados_reparados["excesso_volume"], 0)

    def test_restricoes_individuais(self):
        instancia = self.criar_instancia_controle()
        solucao = [1, 1, 0]

        instancia["peso_maximo"] = 4
        dados = avaliar_solucao(solucao, instancia)

        self.assertFalse(dados["viavel"])
        self.assertEqual(dados["excesso_peso"], 1)
        self.assertEqual(dados["excesso_volume"], 0)

        instancia["peso_maximo"] = 5
        instancia["volume_maximo"] = 4
        dados = avaliar_solucao(solucao, instancia)

        self.assertFalse(dados["viavel"])
        self.assertEqual(dados["excesso_peso"], 0)
        self.assertEqual(dados["excesso_volume"], 1)

    def test_limite_exato(self):
        instancia = self.criar_instancia_controle()
        dados = avaliar_solucao([1, 1, 0], instancia)

        self.assertEqual(dados["valor"], 27)
        self.assertEqual(dados["peso"], 5)
        self.assertEqual(dados["volume"], 5)
        self.assertTrue(dados["viavel"])

    def test_capacidades_zero(self):
        instancia = self.criar_instancia_controle()
        instancia["peso_maximo"] = 0

        solucao = reparar_solucao([1, 1, 1], instancia)
        dados = avaliar_solucao(solucao, instancia)

        self.assertEqual(solucao, [0, 0, 0])
        self.assertTrue(dados["viavel"])

        instancia = self.criar_instancia_controle()
        instancia["volume_maximo"] = 0

        solucao = reparar_solucao([1, 1, 1], instancia)
        dados = avaliar_solucao(solucao, instancia)

        self.assertEqual(solucao, [0, 0, 0])
        self.assertTrue(dados["viavel"])

    def test_reparo_todas_combinacoes(self):
        quantidade = len(self.instancia["itens"])

        for bits in product([0, 1], repeat=quantidade):
            solucao = list(bits)
            reparada = reparar_solucao(solucao, self.instancia)
            dados = avaliar_solucao(reparada, self.instancia)

            self.assertTrue(dados["viavel"])
            self.assertEqual(solucao, list(bits))

    def test_otimo_instancia_pequena(self):
        quantidade = len(self.instancia["itens"])
        melhor_valor = 0

        for solucao in product([0, 1], repeat=quantidade):
            dados = avaliar_solucao(solucao, self.instancia)

            if dados["viavel"]:
                melhor_valor = max(
                    melhor_valor, dados["valor"]
                )

        self.assertEqual(melhor_valor, 288)

    def test_algoritmos(self):
        for algoritmo in self.algoritmos:
            with self.subTest(algoritmo=algoritmo.__name__):
                with patch(
                    "src.optimization.problem.avaliar_solucao",
                    wraps=avaliar_solucao
                ) as avaliador:
                    resultado = algoritmo(
                        self.instancia,
                        semente=42,
                        max_avaliacoes=200
                    )

                dados = avaliar_solucao(
                    resultado["solucao"], self.instancia
                )

                self.assertEqual(avaliador.call_count, 200)
                self.assertEqual(resultado["avaliacoes"], 200)
                self.assertEqual(len(resultado["historico"]), 200)

                self.assertTrue(dados["viavel"])
                self.assertEqual(dados["valor"], resultado["valor"])
                self.assertEqual(dados["peso"], resultado["peso"])
                self.assertEqual(dados["volume"], resultado["volume"])
                self.assertLessEqual(resultado["valor"], 288)

                historico = resultado["historico"]
                indices = [indice for indice, _ in historico]
                valores = [valor for _, valor in historico]

                self.assertEqual(indices, list(range(1, 201)))
                self.assertEqual(valores[-1], resultado["valor"])

                self.assertTrue(
                    all(
                        valores[i] <= valores[i + 1]
                        for i in range(len(valores) - 1)
                    )
                )

    def test_reprodutibilidade(self):
        for algoritmo in self.algoritmos:
            with self.subTest(algoritmo=algoritmo.__name__):
                resultado1 = algoritmo(
                    self.instancia,
                    semente=42,
                    max_avaliacoes=200
                )

                resultado2 = algoritmo(
                    self.instancia,
                    semente=42,
                    max_avaliacoes=200
                )

                self.assertEqual(
                    resultado1["valor"],
                    resultado2["valor"]
                )

                self.assertEqual(
                    resultado1["solucao"],
                    resultado2["solucao"]
                )

                self.assertEqual(
                    resultado1["historico"],
                    resultado2["historico"]
                )

    def test_ids_selecionados(self):
        instancia = self.criar_instancia_controle()
        solucao = [1, 0, 1]

        ids = obter_ids_selecionados(solucao, instancia)

        self.assertEqual(ids, "1|3")

if __name__ == "__main__":
    unittest.main()