"""
src/features.py

Funções de engenharia de atributos. Cada função recebe a base unificada
(saída de src.merge.montar_base_unificada) e devolve o dataframe com
colunas NOVAS -- nunca remove linhas, pra manter dev e teste sempre com
a granularidade original.
"""

import numpy as np
import pandas as pd

# Limite usado para tratar outliers de prazo: baseado no percentil 99 do
# prazo observado na base de desenvolvimento (~93 dias), arredondado para
# 90 por ser um número "de negócio" mais simples de justificar (~3 meses).
PRAZO_LIMITE_SUPERIOR = 90


def construir_features_calendario(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria variáveis derivadas das datas de emissão e vencimento da cobrança.
    """
    df = df.copy()

    # Prazo "cru", sem tratamento -- pode conter outliers (vencimento
    # muito distante da emissão, ou até ANTES da emissão).
    prazo_bruto = (df["DATA_VENCIMENTO"] - df["DATA_EMISSAO_DOCUMENTO"]).dt.days

    # Guarda a informação "esse registro tinha uma data estranha" como
    # variável própria, em vez de simplesmente apagar o problema. Cabe ao
    # modelo decidir se isso importa ou não -- não é nossa decisão aqui.
    df["PRAZO_ATIPICO"] = ((prazo_bruto < 0) | (prazo_bruto > PRAZO_LIMITE_SUPERIOR)).astype(int)

    # .clip() "corta" valores fora do intervalo [0, limite] para o limite
    # mais próximo, em vez de deixar um valor extremo (-420 ou 2677)
    # dominar a escala da variável.
    df["PRAZO_PAGAMENTO"] = prazo_bruto.clip(lower=0, upper=PRAZO_LIMITE_SUPERIOR)

    df["MES_EMISSAO"] = df["DATA_EMISSAO_DOCUMENTO"].dt.month
    df["MES_VENCIMENTO"] = df["DATA_VENCIMENTO"].dt.month
    df["TRIMESTRE_EMISSAO"] = df["DATA_EMISSAO_DOCUMENTO"].dt.quarter
    df["TRIMESTRE_VENCIMENTO"] = df["DATA_VENCIMENTO"].dt.quarter
    df["DIA_EMISSAO"] = df["DATA_EMISSAO_DOCUMENTO"].dt.day
    df["DIA_VENCIMENTO"] = df["DATA_VENCIMENTO"].dt.day
    df["MESMO_MES"] = (df["MES_EMISSAO"] == df["MES_VENCIMENTO"]).astype(int)
    df["MESMO_TRIMESTRE"] = (df["TRIMESTRE_EMISSAO"] == df["TRIMESTRE_VENCIMENTO"]).astype(int)

    return df


def construir_features_cadastrais(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria variáveis derivadas das informações cadastrais do cliente.
    """
    df = df.copy()

    # FLAG_PF: 'X' = pessoa física, NaN = pessoa jurídica (dicionário de
    # dados do case). .notna() vira True quando existe 'X' -> cliente é PF.
    df["EH_PESSOA_FISICA"] = df["FLAG_PF"].notna().astype(int)

    # Tempo de relacionamento do cliente até a safra da cobrança atual.
    # clip(lower=0): elimina os poucos casos (92) onde a diferença deu
    # negativa por inconsistência de datas -- não pode haver "tempo de
    # cadastro negativo" de verdade.
    tempo_cadastro = (df["SAFRA_REF"] - df["DATA_CADASTRO"]).dt.days
    df["TEMPO_CADASTRO_DIAS"] = tempo_cadastro.clip(lower=0)

    # Colunas categóricas com nulos genuínos (Passo 4): preenchidas com
    # uma categoria explícita em vez de imputação estatística (moda),
    # preservando o sinal de "informação não disponível".
    colunas_categoricas = ["SEGMENTO_INDUSTRIAL", "PORTE", "DOMINIO_EMAIL", "DDD", "CEP_2_DIG"]
    for col in colunas_categoricas:
        df[col] = df[col].fillna("Desconhecido")

    return df


def construir_features_info(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria variáveis derivadas das informações mensais do cliente
    (renda e número de funcionários).
    """
    df = df.copy()

    # Flags de ausência: preservam o sinal de "não informado", mesmo
    # que o valor numérico venha a ser imputado mais tarde na etapa
    # de modelagem (e só para os modelos que exigirem isso).
    df["RENDA_MES_ANTERIOR_AUSENTE"] = df["RENDA_MES_ANTERIOR"].isna().astype(int)
    df["NO_FUNCIONARIOS_AUSENTE"] = df["NO_FUNCIONARIOS"].isna().astype(int)

    # .replace(0, np.nan): transforma os 214 casos de "0 funcionários"
    # em NaN ANTES de dividir, pra evitar que a divisão gere "inf"
    # (infinito) -- um valor que não é erro em Python, mas que corrompe
    # estatísticas e treinamento de modelo silenciosamente se deixado
    # passar. Depois disso, o NaN resultante é tratado como qualquer
    # outro valor ausente numérico.
    funcionarios_seguro = df["NO_FUNCIONARIOS"].replace(0, np.nan)
    df["RENDA_POR_FUNCIONARIO"] = df["RENDA_MES_ANTERIOR"] / funcionarios_seguro

    return df


def construir_features_historico(
    df_referencia: pd.DataFrame,
    df_historico: pd.DataFrame,
) -> pd.DataFrame:
    """
    Cria features de histórico comportamental do cliente, sem vazamento
    de dados: para cada linha de df_referencia, só entram no cálculo
    cobranças de df_historico do MESMO cliente com SAFRA_REF
    ESTRITAMENTE ANTERIOR.

    df_referencia: base para a qual queremos calcular as features
                   (base_dev OU base_teste).
    df_historico:  SEMPRE a base de pagamentos de DESENVOLVIMENTO
                   (contém TARGET e DIAS_ATRASO -- é o único "passado
                   conhecido" que temos, inclusive para prever o teste).
    """
    # 1. Resume o histórico por (cliente, safra): o que aconteceu com
    #    esse cliente em cada mês.
    resumo = df_historico.groupby(["ID_CLIENTE", "SAFRA_REF"]).agg(
        QTD_COBRANCAS=("TARGET", "count"),
        QTD_INADIMPLENCIAS=("TARGET", "sum"),
        SOMA_DIAS_ATRASO=("DIAS_ATRASO", "sum"),
        MAX_DIAS_ATRASO_MES=("DIAS_ATRASO", "max"),
    ).reset_index()

    # 2. Acumula por cliente ao longo do tempo. cumsum soma tudo até
    #    (e incluindo) aquela safra; cummax guarda o pior atraso já
    #    visto até aquela safra.
    resumo = resumo.sort_values(["ID_CLIENTE", "SAFRA_REF"])
    resumo["QTD_COBRANCAS_HIST"] = resumo.groupby("ID_CLIENTE")["QTD_COBRANCAS"].cumsum()
    resumo["QTD_INADIMPLENCIAS_HIST"] = resumo.groupby("ID_CLIENTE")["QTD_INADIMPLENCIAS"].cumsum()
    resumo["SOMA_DIAS_ATRASO_HIST"] = resumo.groupby("ID_CLIENTE")["SOMA_DIAS_ATRASO"].cumsum()
    resumo["MAX_DIAS_ATRASO_HIST"] = resumo.groupby("ID_CLIENTE")["MAX_DIAS_ATRASO_MES"].cummax()

    colunas_hist = [
        "ID_CLIENTE", "SAFRA_REF", "QTD_COBRANCAS_HIST",
        "QTD_INADIMPLENCIAS_HIST", "SOMA_DIAS_ATRASO_HIST", "MAX_DIAS_ATRASO_HIST",
    ]

    # merge_asof EXIGE que os dois lados estejam ordenados globalmente
    # pela coluna "on" (SAFRA_REF) -- não só por cliente. Por isso
    # ordenamos de novo aqui, só por SAFRA_REF.
    resumo_ordenado = resumo.sort_values("SAFRA_REF")

    # Guarda a ordem original de df_referencia para restaurar depois,
    # já que merge_asof também exige que ELE esteja ordenado por SAFRA_REF
    # -- sem isso, as linhas do resultado sairiam fora de ordem em
    # relação ao restante da base.
    ordem_original = df_referencia.index
    referencia_ordenada = df_referencia.sort_values("SAFRA_REF")

    resultado = pd.merge_asof(
        referencia_ordenada,
        resumo_ordenado[colunas_hist],
        on="SAFRA_REF",
        by="ID_CLIENTE",
        direction="backward",       # busca pra trás no tempo
        allow_exact_matches=False,  # NUNCA inclui a própria safra da linha
    )
    resultado = resultado.set_index(referencia_ordenada.index).loc[ordem_original]

    # Transforma os acumulados brutos em taxas/médias, mais fáceis do
    # modelo aproveitar do que somas com escalas diferentes.
    resultado["TAXA_INADIMPLENCIA_HIST"] = (
        resultado["QTD_INADIMPLENCIAS_HIST"] / resultado["QTD_COBRANCAS_HIST"]
    )
    resultado["MEDIA_DIAS_ATRASO_HIST"] = (
        resultado["SOMA_DIAS_ATRASO_HIST"] / resultado["QTD_COBRANCAS_HIST"]
    )

    # Cliente sem nenhuma cobrança anterior (primeira cobrança dele, ou
    # cliente novo que não existe em base_pagamentos_desenvolvimento)
    # não encontra correspondência no merge_asof -> fica NaN. Marcamos
    # isso explicitamente em vez de deixar escondido.
    resultado["CLIENTE_SEM_HISTORICO"] = resultado["QTD_COBRANCAS_HIST"].isna().astype(int)

    # As somas intermediárias já cumpriram seu papel (calcular as taxas
    # acima); descartamos pra não deixar colunas redundantes na base.
    resultado = resultado.drop(columns=["QTD_INADIMPLENCIAS_HIST", "SOMA_DIAS_ATRASO_HIST"])

    return resultado


# Colunas que NÃO entram no modelo: identificadores, datas brutas
# (já convertidas em features), e colunas de vazamento (derivadas
# diretamente do resultado do pagamento).
COLUNAS_EXCLUIDAS = [
    "ID_CLIENTE", "SAFRA_REF",
    "DATA_EMISSAO_DOCUMENTO", "DATA_VENCIMENTO", "DATA_CADASTRO", "DATA_PAGAMENTO",
    "DIAS_ATRASO", "TARGET",
    "FLAG_PF",
]

FEATURES_CATEGORICAS = ["SEGMENTO_INDUSTRIAL", "DOMINIO_EMAIL", "PORTE", "DDD", "CEP_2_DIG"]


if __name__ == "__main__":
    from src.data import (
        carregar_base_cadastral,
        carregar_base_info,
        carregar_base_pagamentos_desenvolvimento,
    )
    from src.target import construir_target
    from src.merge import montar_base_unificada

    cadastral = carregar_base_cadastral()
    info = carregar_base_info()
    pagamentos_dev = construir_target(carregar_base_pagamentos_desenvolvimento())
    base_dev = montar_base_unificada(pagamentos_dev, cadastral, info)


    base_dev = construir_features_calendario(base_dev)

    print("PRAZO_ATIPICO:")
    print(base_dev["PRAZO_ATIPICO"].value_counts())
    print()
    print(base_dev["PRAZO_PAGAMENTO"].describe())


    base_dev = construir_features_cadastrais(base_dev)

    print("EH_PESSOA_FISICA:")
    print(base_dev["EH_PESSOA_FISICA"].value_counts())
    print()
    print(base_dev["TEMPO_CADASTRO_DIAS"].describe())
    print()
    print("Nulos restantes nas colunas categóricas:")
    print(base_dev[["SEGMENTO_INDUSTRIAL", "PORTE", "DOMINIO_EMAIL", "DDD", "CEP_2_DIG"]].isna().sum())


    base_dev = construir_features_info(base_dev)

    print("RENDA_MES_ANTERIOR_AUSENTE:", base_dev["RENDA_MES_ANTERIOR_AUSENTE"].sum())
    print("NO_FUNCIONARIOS_AUSENTE:", base_dev["NO_FUNCIONARIOS_AUSENTE"].sum())
    print()
    print(base_dev["RENDA_POR_FUNCIONARIO"].describe())


    from src.data import carregar_base_pagamentos_teste
    from src.merge import montar_base_unificada

    pagamentos_teste = carregar_base_pagamentos_teste()
    base_teste = montar_base_unificada(pagamentos_teste, cadastral, info)
    base_teste = construir_features_calendario(base_teste)
    base_teste = construir_features_cadastrais(base_teste)
    base_teste = construir_features_info(base_teste)

    # Note: df_historico é SEMPRE pagamentos_dev, mesmo para calcular
    # o histórico da base de teste.
    base_dev = construir_features_historico(base_dev, pagamentos_dev)
    base_teste = construir_features_historico(base_teste, pagamentos_dev)

    print("=== dev ===")
    print("Sem histórico:", base_dev["CLIENTE_SEM_HISTORICO"].sum(), "de", len(base_dev))
    print(base_dev[["QTD_COBRANCAS_HIST", "TAXA_INADIMPLENCIA_HIST", "MEDIA_DIAS_ATRASO_HIST"]].describe())
    print()
    print("=== teste ===")
    print("Sem histórico:", base_teste["CLIENTE_SEM_HISTORICO"].sum(), "de", len(base_teste))