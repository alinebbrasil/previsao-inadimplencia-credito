# Case Técnico — Cientista de Dados Júnior | Datarisk

Modelo preditivo para estimar a **probabilidade de inadimplência** (pagamento
realizado com 5 dias ou mais de atraso) em cobranças mensais, a partir do
histórico de pagamentos, informações cadastrais e dados mensais de
acompanhamento dos clientes.

## Sumário

1. [Estrutura do projeto](#1-estrutura-do-projeto)
2. [Como reproduzir a solução](#2-como-reproduzir-a-solução)
3. [Bases de dados](#3-bases-de-dados)
4. [Metodologia](#4-metodologia)
5. [Decisões importantes e justificativas](#5-decisões-importantes-e-justificativas)
6. [Resultados](#6-resultados)
7. [Limitações e possíveis melhorias futuras](#7-limitações-e-possíveis-melhorias-futuras)
8. [Fontes consultadas](#8-fontes-consultadas)

---

## 1. Estrutura do projeto

```
datarisk-case/
├── data/
│   └── raw/                    # bases brutas (não incluídas na entrega)
├── notebooks/
│   └── 01_exploracao.ipynb     # notebook principal: análise, decisões e resultados
├── outputs/
│   └── submissao_case.csv      # arquivo de previsões final
├── src/                        # lógica reutilizável, importada pelo notebook
│   ├── data.py                 # carregamento das 4 bases brutas
│   ├── target.py                # construção da variável TARGET
│   ├── merge.py                 # unificação das bases
│   ├── features.py              # engenharia de atributos
│   └── split.py                 # divisão treino/validação out-of-time
├── requirements.txt
└── README.md
```

A lógica que precisa ser **idêntica** entre o treino do modelo e a geração
da submissão final (carregamento, junções, criação de variáveis) vive em
`src/`, como funções — tanto o notebook quanto a célula final de geração da submissão reutilizam exatamente o mesmo código, evitando divergência entre
o que foi validado e o que é efetivamente enviado para produção.

## 2. Como reproduzir a solução

1. Coloque os 4 arquivos `.csv` fornecidos pelo case dentro de `data/raw/`.
2. Crie e ative um ambiente virtual Python:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\Activate.ps1
   # Mac/Linux:
   source .venv/bin/activate
   ```
3. Instale as dependências:
   ```bash
   pip install -r requirements.txt
   ```
4. Abra `notebooks/01_exploracao.ipynb`, selecione o kernel do `.venv`
   criado, e execute **"Restart Kernel and Run All"**.
5. O arquivo `outputs/submissao_case.csv` é gerado automaticamente na
   última célula do notebook.

## 3. Bases de dados

| Base | Granularidade | Papel |
|---|---|---|
| `base_cadastral.csv` | 1 linha por cliente | Informações cadastrais fixas (porte, segmento, cadastro) |
| `base_info.csv` | 1 linha por cliente-mês | Renda e nº de funcionários, atualizados mensalmente |
| `base_pagamentos_desenvolvimento.csv` | 1 linha por cobrança | Histórico de cobranças com resultado conhecido (usada para treino e como fonte de histórico comportamental) |
| `base_pagamentos_teste.csv` | 1 linha por cobrança | Cobranças recentes sem resultado conhecido — alvo da previsão final |

As relações entre as bases foram verificadas antes de qualquer junção
(unicidade de `ID_CLIENTE` em `base_cadastral`, de `ID_CLIENTE`+`SAFRA_REF`
em `base_info`), garantindo que os merges não alterassem a quantidade de
linhas da base de pagamentos.

## 4. Metodologia

O desenvolvimento seguiu 11 etapas, documentadas em detalhe (com
justificativas) no próprio notebook:

1. **Estrutura e ambiente** — projeto organizado em módulos reprodutíveis.
2. **Carregamento das bases** — leitura com tipagem correta e verificação
   de granularidade.
3. **Construção do TARGET** — `DIAS_ATRASO = DATA_PAGAMENTO - DATA_VENCIMENTO`;
   `TARGET = 1` se `DIAS_ATRASO >= 5`.
4. **Análise de valores ausentes** — distinção entre nulos genuínos e
   categorias codificadas como nulo (ex: `FLAG_PF`).
5. **Unificação das bases** — junção por `ID_CLIENTE` e `SAFRA_REF`.
6. **Engenharia de atributos**, em 4 grupos:
   - **6a.** Calendário e prazo (com tratamento de outliers via `clip` + flag)
   - **6b.** Cadastrais (flag de pessoa física, tempo de relacionamento)
   - **6c.** Informações mensais (renda, funcionários, renda por funcionário)
   - **6d.** Histórico comportamental do cliente, construído sem vazamento de
     dados temporal (via `pd.merge_asof`, comparando apenas com o passado de
     cada cliente)
7. **Divisão treino/validação out-of-time** — últimas 5 safras de
   desenvolvimento (fev–jun/2021) reservadas para validação, espelhando o
   horizonte de 5 meses da base de teste real.
8. **Treinamento** — Regressão Logística (baseline) e
   `HistGradientBoostingClassifier` (modelo principal).
9. **Avaliação completa** — ROC-AUC, KS, Brier score e curva de calibração.
10. **Otimização de hiperparâmetros** — `RandomizedSearchCV` com validação
    cruzada temporal (`TimeSeriesSplit`).
11. **Geração da submissão** — modelo final retreinado com 100% da base de
    desenvolvimento, aplicado sobre a base de teste.

## 5. Decisões importantes e justificativas

- **Métrica de avaliação:** o case pede probabilidade, não classificação
  binária — por isso a seleção de modelo e a otimização de hiperparâmetros
  usaram ROC-AUC (métrica de ranqueamento) em vez de métricas dependentes de
  threshold (F1, precisão, recall).

- **Validação out-of-time:** dados com componente temporal não foram
  divididos aleatoriamente. A divisão por safra simula, durante o
  desenvolvimento, a mesma situação real que o modelo enfrentará em
  produção — treinar apenas com o passado, prever o futuro.

- **Histórico comportamental sem vazamento:** as features de histórico do
  cliente (Passo 6d) só consideram cobranças estritamente anteriores à
  safra de cada linha, e usam exclusivamente `base_pagamentos_desenvolvimento`
  como fonte — inclusive para calcular o histórico da base de teste, já
  que nenhuma linha de teste tem resultado de pagamento conhecido.

- **Tratamento de valores ausentes:** nulos genuínos não foram imputados
  na etapa de engenharia de atributos — a decisão foi adiada para a
  modelagem, já que o modelo escolhido (`HistGradientBoostingClassifier`)
  lida nativamente com `NaN`. Colunas categóricas com nulos genuínos
  receberam uma categoria explícita (`"Desconhecido"`) em vez de imputação
  estatística, preservando o sinal de "informação não disponível".

- **Outliers de data:** identificados na construção do `PRAZO_PAGAMENTO`
  (valores negativos ou muito distantes do padrão da base). Em vez de
  remover as linhas — inviável para a base de teste, que precisa de
  previsão para todas as cobranças — os valores foram limitados (`clip`
  entre 0 e 90 dias) e sinalizados por uma variável binária (`PRAZO_ATIPICO`).

- **Escolha do modelo:** `HistGradientBoostingClassifier` foi selecionado
  como modelo principal por combinar bom desempenho em dados tabulares,
  suporte nativo a valores ausentes e variáveis categóricas, e boa
  calibração de probabilidade "de fábrica" (otimiza `log_loss` diretamente,
  ao contrário de um Random Forest tradicional).

- **Hiperparâmetros:** a otimização (Passo 10) não superou os
  hiperparâmetros padrão do modelo (AUC de validação praticamente idêntico).
  Optou-se por manter a versão padrão, mais simples e igualmente eficaz.

## 6. Resultados

Avaliação na validação out-of-time (fev–jun/2021):

| Métrica | Regressão Logística (baseline) | HistGradientBoosting (principal) |
|---|---|---|
| ROC-AUC | 0,878 | 0,931 |
| KS | 0,632 | 0,743 |
| Brier score | 0,0429 | 0,0368 |

Distribuição das probabilidades geradas para a base de teste
(`submissao_case.csv`, 12.275 linhas):

| Estatística | Valor |
|---|---|
| Média | 0,0367 |
| Desvio padrão | 0,1143 |
| Mínimo | 0,0001 |
| Mediana | 0,0040 |
| Máximo | 0,9578 |

A probabilidade média prevista na base de teste é inferior à taxa
histórica geral de desenvolvimento (~7%), mas compatível com a tendência
observada nas últimas safras de desenvolvimento e com o perfil de
histórico favorável de parte dos clientes de teste. Ponto de atenção para
monitoramento em produção.

## 7. Limitações e possíveis melhorias futuras

- **Qualidade de dado:** foram identificadas inconsistências pontuais em
  `DATA_VENCIMENTO` (datas muito distantes da emissão) e uma linha
  duplicada em `base_pagamentos_desenvolvimento`, tratadas caso a caso e
  documentadas no notebook. Uma investigação mais aprofundada da origem
  desses casos (com acesso à equipe responsável pelos dados) poderia
  permitir um tratamento mais preciso.
- **Choque macroeconômico:** identificado um pico na taxa de inadimplência
  em fev–mar/2020, coincidindo com o início da pandemia de Covid-19.
  Nenhum tratamento especial foi aplicado; um modelo mais sofisticado
  poderia incorporar variáveis macroeconômicas externas para capturar esse
  tipo de efeito.
- **Modelos alternativos:** XGBoost e LightGBM não foram testados, mas são
  candidatos razoáveis ao papel do `HistGradientBoostingClassifier`, com
  desempenho tipicamente similar em problemas dessa natureza.
- **Variáveis geográficas:** `DDD` e `CEP_2_DIG` foram usadas em sua forma
  bruta (alta cardinalidade). Agrupá-las em regiões poderia simplificar o
  modelo sem perda relevante de informação.
- **Monitoramento:** por se tratar de um modelo que roda periodicamente
  (conforme descrito no contexto do case), seria importante instrumentar
  monitoramento de *drift* — tanto nas variáveis de entrada quanto na
  taxa de inadimplência real observada mês a mês, comparada à prevista.

## 8. Fontes consultadas

- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). *Why do tree-based
  models still outperform deep learning on typical tabular data?*
  NeurIPS. [arxiv.org/abs/2207.08815](https://arxiv.org/abs/2207.08815)
- Bergstra, J., & Bengio, Y. (2012). *Random Search for Hyper-Parameter
  Optimization.* Journal of Machine Learning Research.
- Documentação oficial do scikit-learn: `HistGradientBoostingClassifier`,
  `RandomizedSearchCV`, `TimeSeriesSplit`, `calibration_curve`.
  [scikit-learn.org](https://scikit-learn.org)
- Documentação oficial do pandas: `merge_asof`.
  [pandas.pydata.org](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html)