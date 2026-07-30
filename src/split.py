"""
src/split.py

Divisão treino/validação respeitando a ordem temporal dos dados
(out-of-time split) -- nunca embaralhar cobranças no tempo.
"""

import pandas as pd

# Últimas 5 safras de desenvolvimento reservadas para validação, para
# espelhar o horizonte de 5 meses da base de teste real (jul-nov/2021).
DATA_CORTE_VALIDACAO = pd.Timestamp("2021-02-01")


def dividir_treino_validacao(df: pd.DataFrame):
    """
    Recebe a base de desenvolvimento (com TARGET) e devolve
    (treino, validacao), divididos pela SAFRA_REF -- nunca aleatoriamente.
    """
    treino = df[df["SAFRA_REF"] < DATA_CORTE_VALIDACAO].copy()
    validacao = df[df["SAFRA_REF"] >= DATA_CORTE_VALIDACAO].copy()
    return treino, validacao