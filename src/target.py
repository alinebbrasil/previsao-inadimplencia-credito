"""
src/target.py

Constrói a variável TARGET (inadimplência) a partir da base de
desenvolvimento.

Regra de negócio (definida no PDF do case): um pagamento é considerado
inadimplente se for realizado com 5 dias OU MAIS de atraso em relação
à DATA_VENCIMENTO.

Importante: essa função só pode ser aplicada em
base_pagamentos_desenvolvimento, porque é a única base que tem a coluna
DATA_PAGAMENTO. A base_pagamentos_teste não tem essa coluna -- é
justamente o que vamos prever para ela.
"""

import pandas as pd

# Deixamos o limite como uma constante nomeada (em vez de escrever "5"
# direto dentro da função) para deixar claro que esse número vem de uma
# regra de negócio específica do case, e não é um valor arbitrário do código.
DIAS_ATRASO_LIMITE = 5


def construir_target(df_pagamentos: pd.DataFrame) -> pd.DataFrame:
    """
    Recebe o dataframe de pagamentos de DESENVOLVIMENTO (o retorno de
    src.data.carregar_base_pagamentos_desenvolvimento) e devolve uma
    CÓPIA com duas colunas novas:

    - DIAS_ATRASO: diferença em dias entre pagamento e vencimento.
                   Positivo = atrasou. Zero ou negativo = pagou em dia
                   ou adiantado.
    - TARGET: 1 se DIAS_ATRASO >= 5 (inadimplente), 0 caso contrário.

    Antes de calcular o atraso, remove linhas 100% duplicadas -- ou seja,
    cobranças com todas as colunas idênticas, que representariam o mesmo
    evento contado duas vezes.

    """
    # .copy() evita alterar o dataframe original que foi passado como
    # argumento -- boa prática pra não ter efeitos colaterais inesperados
    # em outras partes do código que ainda usam o df original.
    df = df_pagamentos.copy()

    # drop_duplicates() sem argumentos remove linhas onde TODAS as colunas
    # são iguais a outra linha, mantendo só a primeira ocorrência.
    linhas_antes = len(df)
    df = df.drop_duplicates()
    linhas_removidas = linhas_antes - len(df)
    if linhas_removidas > 0:
        print(f"Removidas {linhas_removidas} linha(s) duplicada(s) de {linhas_antes}.")

    # Subtrair duas colunas datetime no pandas gera um "Timedelta".
    # .dt.days extrai só o número de dias inteiro dessa diferença.
    df["DIAS_ATRASO"] = (df["DATA_PAGAMENTO"] - df["DATA_VENCIMENTO"]).dt.days

    # A comparação ">= 5" gera True/False; .astype(int) converte pra 1/0,
    # que é o formato padrão esperado para uma variável target binária.
    df["TARGET"] = (df["DIAS_ATRASO"] >= DIAS_ATRASO_LIMITE).astype(int)

    return df


# Smoke test: roda só quando executamos este arquivo diretamente como módulo.
if __name__ == "__main__":
    from src.data import carregar_base_pagamentos_desenvolvimento

    pagamentos = carregar_base_pagamentos_desenvolvimento()
    pagamentos = construir_target(pagamentos)

    print("Distribuição do target:")
    print(pagamentos["TARGET"].value_counts(normalize=True))
    print()
    print("Estatísticas de DIAS_ATRASO:")
    print(pagamentos["DIAS_ATRASO"].describe())