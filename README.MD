# Trabalho 2 — Aprendizado de Máquina e Computação Natural

| Aluno | Email |
| :--- | :--- |
|Gustavo Henrique D'Anunciação Ferreira |ghferreira92@gmail.com |
| | |

---

## 1. Visão Geral do Projeto

Este trabalho compreende duas investigações computacionais independentes e complementares:
- **Parte 1 — Aprendizado Supervisionado e Ensembles:** Análise exploratória, pré-processamento livre de *data leakage* via `Pipeline`/`ColumnTransformer` e comparação experimental rigorosa de cinco classificadores (`DecisionTreeClassifier`, `KNeighborsClassifier`, `SVC`, `RandomForestClassifier` e `AdaBoostClassifier`) aplicados à predição de evasão de clientes no setor de telecomunicações (*Telco Customer Churn*).
- **Parte 2 — Computação Natural (Meta-heurísticas de Otimização):** Formulação matemática e implementação própria (do zero) de três meta-heurísticas — **Algoritmo Genético (AG)**, **Inteligência de Enxame (PSO/ACO)** e **Sistema Imunológico Artificial (CLONALG)** — aplicadas à resolução de um mesmo problema da lista oficial de 50 problemas de otimização sob orçamento computacional equivalente.

---

## 2. Parte 1 — Escolha da Base e Justificativa

### 2.1. Identificação e Ficha Técnica da Base

| Campo | Descrição |
| :--- | :--- |
| **Nome da Base** | *Telco Customer Churn* ([data/raw/Telecom_Churn.csv](data/raw/Telecom_Churn.csv)) |
| **Endereço de Origem** | https://www.kaggle.com/datasets/blastchar/telco-customer-churn |
| **Autoria** | *IBM Sample Data Sets* (IBM Cognos Analytics / IBM Watson Analytics), disponibilizada no Kaggle por *BlastChar*. |
| **Licença / Condições de Uso** | *Database Contents License (DbCL) v1.0* (uso público para fins acadêmicos e de pesquisa). |
| **Descrição do Domínio** | Setor de Telecomunicações (B2C). O problema consiste em prever a evasão de clientes (*churn*) a partir de características demográficas, portfólio de serviços contratados (telefonia fixa, múltiplas linhas, internet DSL/fibra óptica, segurança online, backup, proteção de dispositivos, suporte técnico, streaming de TV e filmes) e informações contratuais e financeiras. |
| **Número de Instâncias** | **7.043 amostras** (clientes individuais). |
| **Número de Atributos** | **21 colunas** (1 identificador `customerID`, 19 variáveis preditoras — sendo 3 numéricas e 16 categóricas — e 1 variável-alvo `Churn`). |
| **Variável-Alvo (`Churn`)** | Binária (`No`: 5.174 instâncias [73,46%] \| `Yes`: 1.869 instâncias [26,54%]). |
| **Tipo de Tarefa** | **Classificação Binária Supervisionada**. |

### 2.2. Dicionário de Atributos, Significado das Variáveis e Regras de Negócio

| # | Atributo | Tipo Original | Tipo Semântico | Descrição e Domínio de Valores (Regras de Negócio) |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `customerID` | `object` | Identificador | Código alfanumérico único de identificação do cliente (7.043 valores únicos). Não possui valor preditivo. |
| 2 | `gender` | `object` | Categórica Binária | Gênero do cliente (`Male`: 3.555, `Female`: 3.488). |
| 3 | `SeniorCitizen` | `int64` | Categórica Binária | Indica se o cliente é idoso ($\ge 65$ anos) (`0`: 5.901 [Não], `1`: 1.142 [Sim]). |
| 4 | `Partner` | `object` | Categórica Binária | Indica se o cliente possui parceiro(a)/cônjuge (`No`: 3.641, `Yes`: 3.402). |
| 5 | `Dependents` | `object` | Categórica Binária | Indica se o cliente possui dependentes (`No`: 4.933, `Yes`: 2.110). |
| 6 | `tenure` | `int64` | Numérica Discreta | Tempo de permanência do cliente na operadora em meses (intervalo: `0` a `72` meses; média: `32,37`). |
| 7 | `PhoneService` | `object` | Categórica Binária | Indica se o cliente assina serviço de telefonia fixa (`Yes`: 6.361, `No`: 682). |
| 8 | `MultipleLines` | `object` | Categórica Nominal (3) | Indica se o cliente possui múltiplas linhas telefônicas (`No`: 3.390, `Yes`: 2.971, `No phone service`: 682 — dependente de `PhoneService = No`). |
| 9 | `InternetService` | `object` | Categórica Nominal (3) | Provedor/tecnologia de internet contratada (`Fiber optic`: 3.096, `DSL`: 2.421, `No`: 1.526). |
| 10 | `OnlineSecurity` | `object` | Categórica Nominal (3) | Assinatura de serviço adicional de segurança online (`No`: 3.498, `Yes`: 2.019, `No internet service`: 1.526 — dependente de `InternetService = No`). |
| 11 | `OnlineBackup` | `object` | Categórica Nominal (3) | Assinatura de serviço adicional de backup online (`No`: 3.088, `Yes`: 2.429, `No internet service`: 1.526 — dependente de `InternetService = No`). |
| 12 | `DeviceProtection` | `object` | Categórica Nominal (3) | Assinatura de seguro/proteção de equipamento (`No`: 3.095, `Yes`: 2.422, `No internet service`: 1.526 — dependente de `InternetService = No`). |
| 13 | `TechSupport` | `object` | Categórica Nominal (3) | Assinatura de suporte técnico dedicado (`No`: 3.473, `Yes`: 2.044, `No internet service`: 1.526 — dependente de `InternetService = No`). |
| 14 | `StreamingTV` | `object` | Categórica Nominal (3) | Uso do serviço de internet para streaming de TV (`No`: 2.810, `Yes`: 2.707, `No internet service`: 1.526 — dependente de `InternetService = No`). |
| 15 | `StreamingMovies` | `object` | Categórica Nominal (3) | Uso do serviço de internet para streaming de filmes (`No`: 2.785, `Yes`: 2.732, `No internet service`: 1.526 — dependente de `InternetService = No`). |
| 16 | `Contract` | `object` | Categórica Ordinal/Nominal (3) | Tipo de vigência contratual (`Month-to-month`: 3.875, `Two year`: 1.695, `One year`: 1.473). |
| 17 | `PaperlessBilling` | `object` | Categórica Binária | Indica se a fatura é exclusivamente digital/sem papel (`Yes`: 4.171, `No`: 2.872). |
| 18 | `PaymentMethod` | `object` | Categórica Nominal (4) | Método de pagamento (`Electronic check`: 2.365, `Mailed check`: 1.612, `Bank transfer (automatic)`: 1.544, `Credit card (automatic)`: 1.522). |
| 19 | `MonthlyCharges` | `float64` | Numérica Contínua | Valor mensal cobrado atualmente do cliente em dólares (intervalo: `18,25` a `118,75`; média: `64,76`). |
| 20 | `TotalCharges` | `object` -> `float64` | Numérica Contínua | Valor total acumulado faturado ao cliente desde o início do contrato (`18,80` a `8.684,80` para os 7.032 registros preenchidos; possui 11 valores em branco `" "` onde `tenure == 0`, pois o primeiro ciclo mensal ainda não fechou). |
| 21 | **`Churn`** | `object` | **Alvo Binário** | Variável-alvo que indica se o cliente cancelou o serviço no último mês (`No`: 5.174 [73,46%], `Yes`: 1.869 [26,54%]). |

### 2.3. Justificativa da Escolha
A escolha da base *Telco Customer Churn* resulta da síntese entre conhecimento de domínio e adequação metodológica aos requisitos da Parte 1:

1. **Familiaridade com Dados de Telecomunicações e Análise de *Churn*:** A familiaridade prévia com o setor de telecomunicações e métricas de retenção permite interpretar com profundidade técnica o papel de cada variável (como a relação entre contratos mensais *month-to-month*, ausência de suporte técnico/segurança online e propensão ao cancelamento), enriquecendo a análise crítica dos modelos e de suas matrizes de confusão.
2. **Heterogeneidade de Variáveis e Impacto do Escalonamento:** A coexistência de variáveis numéricas em escalas discrepantes (`tenure` [0–72], `MonthlyCharges` [\$18,25–\$118,75] e `TotalCharges` [\$18,80–\$8.684,80]) com atributos categóricos binários e nominais exige um pipeline estruturado (`ColumnTransformer` com `OneHotEncoder` e `StandardScaler`), permitindo demonstrar empiricamente a sensibilidade à escala do **KNN** e do **SVM** frente aos modelos baseados em árvores (**Decision Tree**, **Random Forest** e **AdaBoost**).
3. **Desbalanceamento Realista de Classes — 73,46% `No` vs. 26,54% `Yes`:** A distribuição moderadamente desbalanceada reflete um problema real de evasão e permite comprovar por que a acurácia isolada é enganosa (um preditor trivial majoritário obteria 73,46% de acurácia com revocação nula na detecção de *churn*), fundamentando o uso de **Precisão Macro, Revocação Macro, F1 Macro e ROC-AUC**.
4. **Desafios Reais de Engenharia e Qualidade de Dados:** A base traz desafios práticos genuínos de pré-processamento: atributo identificador sem valor preditivo (`customerID`), categorias estruturalmente dependentes (`"No internet service"` e `"No phone service"`) e 11 registros com `tenure = 0` cujo `TotalCharges` foi gravado como espaço em branco (`" "`), demandando tratamento explícito sem vazamento de dados (*data leakage*).
5. **Volume Adequado para Validação Cruzada e Busca de Hiperparâmetros:** As **7.043 instâncias** garantem amostragem robusta para divisão estratificada treino/teste e validação cruzada estratificada de 5 *folds*, mantendo tempo de execução viável para o ajuste de hiperparâmetros nos cinco classificadores obrigatórios (incluindo `SVC` com diferentes kernels e valores de $C$).

### 2.4. Limitações da Coleta
- **Fotografia transversal (*cross-sectional*):** Não há histórico temporal mês a mês de evolução da fatura ou de abertura de chamados técnicos antes do cancelamento.
- **Variáveis exógenas não observadas:** Faltam informações sobre disponibilidade e preço de concorrentes por região, qualidade física do sinal/rede e renda familiar.
- **Ausência implícita no primeiro ciclo de faturamento:** 11 clientes recém-ingressos (`tenure = 0`) possuem `TotalCharges` registrado como espaço em branco (`" "`).
- **Colinearidade Estrutural:** O atributo `TotalCharges` é aproximadamente proporcional ao produto `tenure × MonthlyCharges`, além de existirem categorias mutuamente dependentes (os 1.526 clientes com `InternetService = No` possuem automaticamente `"No internet service"` em `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV` e `StreamingMovies`; e os 682 clientes com `PhoneService = No` possuem `"No phone service"` em `MultipleLines`).
- **Perfis Idênticos sem Identificador:** Embora não existam linhas duplicadas considerando `customerID` (0 duplicatas completas), ao desconsiderar `customerID` observam-se 22 linhas com combinações idênticas de atributos e classe (predominantemente novos clientes de 1 mês de contrato com pacotes básicos idênticos).

---

## 3. Parte 1 — Análise Exploratória de Dados

Toda a exploração estatística e visual foi implementada de forma reprodutível no notebook [notebooks/eda.ipynb](notebooks/eda.ipynb), exportando tabelas para `results/tables/` e gráficos em alta resolução (`dpi=300`) para `results/figures/`.

### 3.1. Análise Estrutural, Valores Ausentes e Duplicatas
- **Dimensões (`df.shape`):** `7.043` linhas (amostras) × `21` colunas.
- **Separação Semântica dos Atributos:**
  - **1 Identificador:** `customerID` (`object`, 7.043 valores únicos).
  - **3 Variáveis Numéricas:** `tenure` (`int64`), `MonthlyCharges` (`float64`) e `TotalCharges` (`object` no CSV bruto devido a 11 strings `" "`, convertida para `float64`).
  - **16 Variáveis Categóricas Preditoras:** `SeniorCitizen` (codificada originalmente como `int64` `0`/`1`), `gender`, `Partner`, `Dependents`, `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling` e `PaymentMethod`.
  - **1 Variável-Alvo:** `Churn` (`No` / `Yes`).
- **Valores Ausentes:**
  - Não existem valores `NaN` explícitos no CSV original (`df.isnull().sum() == 0` em todas as 21 colunas).
  - Contudo, a coluna `TotalCharges` contém **11 valores preenchidos com espaço em branco (`" "`)**, equivalentes a **0,156%** da base. A inspeção dessas 11 linhas revelou que **todas possuem `tenure = 0`** (clientes no primeiro mês de vigência contratual que ainda não fecharam o primeiro ciclo acumulado de cobrança) e todas pertencem à classe `Churn = No`.
- **Registros Duplicados:**
  - **Duplicatas exatas completas (incluindo `customerID`):** **0 registros**.
  - **Perfis idênticos desconsiderando `customerID`:** **22 registros** (0,31% da base), correspondentes a assinantes distintos que contrataram pacotes básicos idênticos (em sua maioria novos clientes com `tenure = 1` mês em contrato mensal).

---

### 3.2. Análise da classe e Desbalanceamento

| Classe (`Churn`) | Quantidade de Clientes | Percentual (%) |
| :--- | ---: | ---: |
| **No** (Permaneceu) | 5.174 | 73,46% |
| **Yes** (Cancelou) | 1.869 | 26,54% |
| **Total** | **7.043** | **100,00%** |

- **Interpretação:** Verifica-se um **desbalanceamento moderado de classes** na razão de **2,77 : 1** a favor da classe `No`. Isso implica que um modelo degenerado que previsse sempre `No` atingiria 73,46% de acurácia global, mas 0% de revocação na classe `Yes` (F1 Macro = 0,4235), justificando o acompanhamento conjunto de **Acurácia, Precisão Macro, Revocação Macro, F1 Macro e ROC-AUC**.

![Distribuição da Variável-Alvo Churn](results/figures/eda_target_distribution.png)

---

### 3.3. Estatísticas Descritivas, Assimetria e Outliers das variáveis numéricas

| Atributo | Válidos | Ausentes | Ausentes (%) | Média | Desvio-Padrão | Mín | Q1 (25%) | Mediana (50%) | Q3 (75%) | Máx | Assimetria (*Skew*) | Outliers IQR ($1{,}5 \times \text{IQR}$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tenure` | 7.043 | 0 | 0,000% | 32,37 | 24,56 | 0,00 | 9,00 | 29,00 | 55,00 | 72,00 | +0,240 | **0** |
| `MonthlyCharges` | 7.043 | 0 | 0,000% | 64,76 | 30,09 | 18,25 | 35,50 | 70,35 | 89,85 | 118,75 | -0,221 | **0** |
| `TotalCharges` | 7.032 | 11 | 0,156% | 2.283,30 | 2.266,77 | 18,80 | 401,45 | 1.397,47 | 3.794,74 | 8.684,80 | +0,962 | **0** |

- **Interpretação das Distribuições Numéricas:**
  1. **`tenure` (Tempo de permanência):** Apresenta distribuição bimodal nas extremidades (concentração de clientes recém-admitidos entre 1–5 meses e de clientes fidelizados próximos a 72 meses). Os clientes que cancelam (`Churn = Yes`) concentram-se fortemente nos primeiros meses (mediana de **10 meses**, contra **38 meses** para `Churn = No`).
  2. **`MonthlyCharges` (Cobrança mensal):** Clientes que cancelam possuem faturas mensais significativamente mais elevadas (mediana de **\$79,65** para `Churn = Yes` vs. **\$64,43** para `Churn = No`), refletindo maior evasão em pacotes caros de fibra óptica.
  3. **`TotalCharges` (Cobrança acumulada):** Apresenta assimetria positiva moderada (`skew = +0,962`), decorrente do acúmulo natural ao longo do tempo (`tenure × MonthlyCharges`).
  4. **Ausência de Outliers Estatísticos:** Nenhuma das três variáveis numéricas apresenta observações fora do intervalo $[Q_1 - 1{,}5 \times \text{IQR},\; Q_3 + 1{,}5 \times \text{IQR}]$ ou com $|Z| > 3$.

![Distribuições e Boxplots das Variáveis Numéricas por Churn](results/figures/eda_numeric_distributions.png)

---

### 3.4. Inspeção das Variáveis Categóricas e Taxas de *Churn*

| Atributo | Cardinalidade | Ausentes | Categoria Mais Frequente | Categoria com Maior *Churn* | Distribuição Completa das Categorias |
| :--- | :-: | :-: | :--- | :--- | :--- |
| `gender` | 2 | 0 | `Male` (3.555 — 50,48%) | `Female` (26,9%) | `Male`: 3.555 (50,5%); `Female`: 3.488 (49,5%) |
| `SeniorCitizen` | 2 | 0 | `0` (5.901 — 83,79%) | `1` (41,7%) | `0`: 5.901 (83,8%); `1`: 1.142 (16,2%) |
| `Partner` | 2 | 0 | `No` (3.641 — 51,70%) | `No` (33,0%) | `No`: 3.641 (51,7%); `Yes`: 3.402 (48,3%) |
| `Dependents` | 2 | 0 | `No` (4.933 — 70,04%) | `No` (31,3%) | `No`: 4.933 (70,0%); `Yes`: 2.110 (30,0%) |
| `PhoneService` | 2 | 0 | `Yes` (6.361 — 90,32%) | `Yes` (26,7%) | `Yes`: 6.361 (90,3%); `No`: 682 (9,7%) |
| `MultipleLines` | 3 | 0 | `No` (3.390 — 48,13%) | `Yes` (28,6%) | `No`: 3.390 (48,1%); `Yes`: 2.971 (42,2%); `No phone service`: 682 (9,7%) |
| `InternetService` | 3 | 0 | `Fiber optic` (3.096 — 43,96%) | `Fiber optic` (41,9%) | `Fiber optic`: 3.096 (44,0%); `DSL`: 2.421 (34,4%); `No`: 1.526 (21,7%) |
| `OnlineSecurity` | 3 | 0 | `No` (3.498 — 49,67%) | `No` (41,8%) | `No`: 3.498 (49,7%); `Yes`: 2.019 (28,7%); `No internet service`: 1.526 (21,7%) |
| `OnlineBackup` | 3 | 0 | `No` (3.088 — 43,84%) | `No` (39,9%) | `No`: 3.088 (43,8%); `Yes`: 2.429 (34,5%); `No internet service`: 1.526 (21,7%) |
| `DeviceProtection` | 3 | 0 | `No` (3.095 — 43,94%) | `No` (39,1%) | `No`: 3.095 (43,9%); `Yes`: 2.422 (34,4%); `No internet service`: 1.526 (21,7%) |
| `TechSupport` | 3 | 0 | `No` (3.473 — 49,31%) | `No` (41,6%) | `No`: 3.473 (49,3%); `Yes`: 2.044 (29,0%); `No internet service`: 1.526 (21,7%) |
| `StreamingTV` | 3 | 0 | `No` (2.810 — 39,90%) | `No` (33,5%) | `No`: 2.810 (39,9%); `Yes`: 2.707 (38,4%); `No internet service`: 1.526 (21,7%) |
| `StreamingMovies` | 3 | 0 | `No` (2.785 — 39,54%) | `No` (33,7%) | `No`: 2.785 (39,5%); `Yes`: 2.732 (38,8%); `No internet service`: 1.526 (21,7%) |
| `Contract` | 3 | 0 | `Month-to-month` (3.875 — 55,02%) | `Month-to-month` (42,7%) | `Month-to-month`: 3.875 (55,0%); `Two year`: 1.695 (24,1%); `One year`: 1.473 (20,9%) |
| `PaperlessBilling` | 2 | 0 | `Yes` (4.171 — 59,22%) | `Yes` (33,6%) | `Yes`: 4.171 (59,2%); `No`: 2.872 (40,8%) |
| `PaymentMethod` | 4 | 0 | `Electronic check` (2.365 — 33,58%) | `Electronic check` (45,3%) | `Electronic check`: 2.365 (33,6%); `Mailed check`: 1.612 (22,9%); `Bank transfer (automatic)`: 1.544 (21,9%); `Credit card (automatic)`: 1.522 (21,6%) |

- **Principais Padrões Identificados nas Categóricas:**
  - **Vigência Contratual (`Contract`):** Clientes em contrato mensal (`Month-to-month`) apresentam **42,7% de evasão**, caindo drasticamente para **11,3%** em contratos anuais (`One year`) e **2,8%** em contratos bianuais (`Two year`).
  - **Tecnologia de Internet e Serviços de Retenção:** Assinantes de fibra óptica (`Fiber optic`) possuem **41,9% de churn** (contra 19,0% no DSL e 7,4% sem internet). A ausência de `OnlineSecurity` (41,8% de churn) e de `TechSupport` (41,6% de churn) eleva substancialmente o risco de cancelamento.
  - **Método de Pagamento (`PaymentMethod`):** Pagamentos manuais via `Electronic check` concentram **45,3% de churn**, enquanto métodos automáticos ficam entre 15,2% e 16,7%.
  - **Perfil Etário (`SeniorCitizen`):** Clientes idosos (`1`) apresentam taxa de cancelamento de **41,7%**, quase o dobro dos clientes não idosos (`0`, com **23,6%**).

![Taxa de Churn por Atributos Categóricos Críticos](results/figures/eda_categorical_churn_rates.png)

---

### 3.5. Matriz de Correlação

- **`tenure` vs. `TotalCharges` ($r = +0{,}83$):** Forte correlação positiva esperada, pois o faturamento acumulado cresce com o tempo de permanência.
- **`MonthlyCharges` vs. `TotalCharges` ($r = +0{,}65$):** Correlação positiva moderada-alta, dado que planos mensais mais caros aceleram o montante acumulado.
- **Correlações com `Churn` (`0=No`, `1=Yes`):**
  - `tenure` ($r = -0{,}35$): Maior tempo de casa reduz significativamente a propensão ao cancelamento.
  - `MonthlyCharges` ($r = +0{,}19$) e `SeniorCitizen` ($r = +0{,}15$): Associados positivamente ao churn.

![Matriz de Correlação](results/figures/eda_correlation_matrix.png)

---

### 3.6. Justificativa Técnica das Decisões de Tratamento dos Dados

1. **Tratamento de Valores Ausentes em `TotalCharges`:**
   - As 11 strings em branco (`" "`) em `TotalCharges` são convertidas para `np.nan` e imputadas via `SimpleImputer(strategy='median')` **exclusivamente dentro do `Pipeline` numérico do `ColumnTransformer`**, ajustado apenas nos *folds* de treino. Isso preserva as 7.043 instâncias e impede data leakage no conjunto de teste.
2. **Remoção de `customerID` e Manutenção das 7.043 Instâncias:**
   - A coluna `customerID` é descartada por ser um identificador único sem capacidade de generalização. As 22 linhas que apresentam combinação idêntica nos demais atributos são mantidas por possuírem `customerID` distintos na base original da IBM (clientes reais diferentes com planos básicos idênticos no início de contrato).
3. **Codificação de Variáveis Categóricas:**
   - Aplica-se `OneHotEncoder(drop='if_binary', handle_unknown='ignore')` às 16 variáveis categóricas preditoras dentro do `ColumnTransformer`. As 6 variáveis binárias geram 1 coluna (`0`/`1`) cada, e as 10 variáveis com 3 ou 4 categorias geram indicadores *one-hot* completos (totalizando 37 colunas categóricas codificadas + 3 numéricas = 40 *features* após transformação).
4. **Manutenção de Valores Numéricos e Escalonamento:**
   - Como há **0 outliers** pelos critérios de IQR e Z-score, nenhuma amostra ou valor numérico é removido ou truncado. Aplica-se `StandardScaler` dentro do `Pipeline` numérico para padronizar as escalas ($\mu = 0, \sigma = 1$), requisito essencial para o cálculo de distâncias no **KNN** e da margem no **SVM**.

---

## 4. Estrutura do Repositório

```text
.
├── README.MD                  # Documentação principal do projeto
├── IA_USAGE.MD                # Registro de uso de ferramentas de IA
├── requirements.txt           # Dependências Python do projeto
├── data/
│   ├── raw/
│   │   └── Telecom_Churn.csv  # Base de dados original imutável (7.043 instâncias, 21 colunas)
│   └── processed/             # Artefatos de dados processados
├── notebooks/
│   └── eda.ipynb              # Notebook de Análise Exploratória de Dados (EDA)
├── src/
│   ├── supervised/            # Código-fonte modular da Parte 1 (Aprendizado Supervisionado)
│   │   ├── preprocess.py      # Pipelines, ColumnTransformer e divisão estratificada
│   │   ├── train_models.py    # Treinamento e validação cruzada dos 5 classificadores
│   │   └── evaluate.py        # Cálculo de métricas, matrizes de confusão e gráficos
│   └── optimization/          # Código-fonte modular da Parte 2 (Computação Natural)
│       ├── problem.py         # Definição do problema, função objetivo, restrições e avaliador
│       ├── genetic.py         # Implementação própria do Algoritmo Genético (AG)
│       ├── swarm.py           # Implementação própria do método de Enxame (PSO/ACO)
│       ├── immune.py          # Implementação própria do Sistema Imunológico (CLONALG)
│       └── experiment.py      # Execuções independentes, sementes e curvas de convergência
├── results/
│   ├── tables/                # Tabelas exportadas (CSV / Markdown / LaTeX)
│   └── figures/               # Gráficos e visualizações em alta resolução (dpi=300)
├── tests/                     # Testes unitários e validação de restrições/avaliador
└── reports/                   # Relatório técnico final em PDF
```
