# Trabalho 2 — Aprendizado de Máquina e Computação Natural

| Aluno | Email |
| :--- | :--- |
|Gustavo Henrique D'Anunciação Ferreira |ghferreira92@gmail.com |
|Eduardo Grillo | |

---

## 1. Visão Geral do Projeto

Este trabalho compreende duas investigações computacionais independentes e complementares:
- **Parte 1 — Aprendizado Supervisionado e Ensembles:** Análise exploratória, pré-processamento livre de *data leakage* via `Pipeline`/`ColumnTransformer` e comparação experimental rigorosa de cinco classificadores (`DecisionTreeClassifier`, `KNeighborsClassifier`, `SVC`, `RandomForestClassifier` e `AdaBoostClassifier`) aplicados à predição de evasão de clientes no setor de telecomunicações (*Telco Customer Churn*).
- **Parte 2 — Computação Natural (Meta-heurísticas de Otimização):** Formulação matemática e implementação própria (do zero) de três meta-heurísticas — **Algoritmo Genético (AG)**, **Inteligência de Enxame (PSO/ACO)** e **Sistema Imunológico Artificial (CLONALG)** — aplicadas à resolução de um mesmo problema da lista oficial de 50 problemas de otimização sob orçamento computacional equivalente.

---

## 2. Como Executar

### Pré-requisitos

Instale as dependências a partir da raiz do projeto:

```bash
pip install -r requirements.txt
```

### Parte 1 — Aprendizado Supervisionado e Ensembles

1. **Análise Exploratória de Dados (EDA):**
   Para abrir e executar o notebook com a análise exploratória e geração dos gráficos/tabelas iniciais:
   ```bash
   jupyter notebook notebooks/eda.ipynb
   ```

2. **Pré-processamento (verificação isolada):**
   Para testar o carregamento, limpeza e divisão treino/teste da base:
   ```bash
   python -m src.supervised.preprocess
   ```

3. **Treinamento e Validação Cruzada (`GridSearchCV`):**
   Para executar apenas a busca de hiperparâmetros com validação cruzada e a comparação de escalonamento:
   ```bash
   python -m src.supervised.train_models
   ```

4. **Pipeline Completo (Treinamento + Avaliação no Teste + Gráficos e Tabelas):**
   Para treinar todos os modelos, avaliá-los no conjunto de teste, rodar os experimentos de escalonamento e balanceamento de classes e salvar todas as tabelas (`results/tables/`) e figuras (`results/figures/`):
   ```bash
   python -m src.supervised.evaluate
   ```

5. **Testes Unitários (Parte 1):**
   Para validar carregamento, pré-processamento, configuração dos 5 modelos, balanceamento de classes e cálculo de métricas (`tests/test_supervised.py`):
   ```bash
   python -m pytest tests/test_supervised.py -v
   ```
   Os 7 testes implementados cobrem:
   - `test_carregar_dados`: remoção de `customerID` e `Churn`, conversão de `TotalCharges` (11 valores `" "` para `NaN`) e `y` binário `{0, 1}`.
   - `test_separar_treino_teste_estratificado`: divisão 80/20 (`5.634` treino, `1.409` teste) mantendo a proporção da classe `Churn`.
   - `test_preprocessador_sem_nulos_e_dimensoes`: zero valores nulos após imputação e saída com `40` colunas após codificação *one-hot*.
   - `test_preprocessador_com_e_sem_escalonamento`: padronização das colunas numéricas ($\mu \approx 0, \sigma \approx 1$) com `StandardScaler` vs. manutenção da escala original.
   - `test_criar_modelos_e_grades`: presença dos 5 classificadores obrigatórios encapsulados em `Pipeline` com suas grades de hiperparâmetros.
   - `test_class_weight_balanced`: propagação de `class_weight="balanced"` para Árvore de Decisão, SVM, Random Forest e estimador base do AdaBoost.
   - `test_avaliar_retorna_metricas_validas`: cálculo das 7 métricas no intervalo `[0, 1]`.
