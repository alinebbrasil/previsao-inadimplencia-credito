"""
src/merge.py

Junta a base de pagamentos (desenvolvimento OU teste) com as informações
cadastrais e mensais dos clientes, formando a base única de modelagem.
"""

import pandas as pd


def montar_base_unificada(
    df_pagamentos: pd.DataFrame,
    df_cadastral: pd.DataFrame,
    df_info: pd.DataFrame,
) -> pd.DataFrame:
    """
    Uma única função usada tanto para a base de desenvolvimento quanto
    para a de teste -- garante que a mesma regra de junção seja aplicada
    nos dois casos, evitando divergência entre treino e inferência.

    df_pagamentos: base de cobranças (com ou sem TARGET/DATA_PAGAMENTO,
                   a função não assume nada sobre essas colunas).
    df_cadastral:  1 linha por ID_CLIENTE.
    df_info:       1 linha por (ID_CLIENTE, SAFRA_REF).
    """
    linhas_antes = len(df_pagamentos)

    df = df_pagamentos.merge(df_cadastral, on="ID_CLIENTE", how="left")
    df = df.merge(df_info, on=["ID_CLIENTE", "SAFRA_REF"], how="left")

    # Checagem de segurança: como as chaves do lado direito são únicas,
    # o número de linhas NÃO pode mudar. Se mudou, algo está errado com
    # a granularidade de uma das bases -- o assert interrompe a execução
    # imediatamente em vez de deixar um bug silencioso seguir adiante.
    assert len(df) == linhas_antes, (
        f"O merge alterou o número de linhas! "
        f"Antes: {linhas_antes}, depois: {len(df)}. "
        f"Verifique se as chaves de base_cadastral/base_info são únicas."
    )

    return df


if __name__ == "__main__":
    from src.data import (
        carregar_base_cadastral,
        carregar_base_info,
        carregar_base_pagamentos_desenvolvimento,
        carregar_base_pagamentos_teste,
    )
    from src.target import construir_target

    cadastral = carregar_base_cadastral()
    info = carregar_base_info()

    pagamentos_dev = carregar_base_pagamentos_desenvolvimento()
    pagamentos_dev = construir_target(pagamentos_dev)
    base_dev = montar_base_unificada(pagamentos_dev, cadastral, info)

    pagamentos_teste = carregar_base_pagamentos_teste()
    base_teste = montar_base_unificada(pagamentos_teste, cadastral, info)

    print("base_dev:", base_dev.shape)
    print("base_teste:", base_teste.shape)
    print()
    print("Nulos em base_dev pós-merge:")
    print(base_dev.isna().sum())