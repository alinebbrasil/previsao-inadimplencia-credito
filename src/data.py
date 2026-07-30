"""
src/data.py

Módulo responsável por CARREGAR as bases brutas do case Datarisk.
Não faz nenhuma transformação de negócio aqui — só leitura e tipagem
correta das colunas. Transformações (merges, features) ficam em outros
módulos, pra manter cada arquivo com uma responsabilidade só.
"""

from pathlib import Path
import pandas as pd

# ---------------------------------------------------------------------------
# Path é a classe do módulo "pathlib" pra trabalhar com caminhos de arquivo.
# Preferimos isso a strings ("data/raw/base.csv") porque funciona igual em
# Windows, Mac e Linux (evita bug de barra "\" vs "/").
#
# __file__ é o caminho deste próprio arquivo (src/data.py).
# .resolve() transforma em caminho absoluto.
# .parent sobe um nível de pasta: de src/data.py -> src/ -> pasta raiz do projeto.
# Por isso usamos .parent.parent: sobe de src/ para a raiz, depois entra em data/raw.
# ---------------------------------------------------------------------------
CAMINHO_DADOS = Path(__file__).resolve().parent.parent / "data" / "raw"


def carregar_base_cadastral() -> pd.DataFrame:
    """
    Carrega base_cadastral.csv.

    Granularidade: 1 linha por cliente (ID_CLIENTE é único nesta base).
    """
    caminho = CAMINHO_DADOS / "base_cadastral.csv"

    df = pd.read_csv(
        caminho,
        sep=";",                          # as bases do case usam ";" como separador, não ","
        parse_dates=["DATA_CADASTRO"],    # já converte essa coluna de texto pra datetime
    )
    return df


def carregar_base_info() -> pd.DataFrame:
    """
    Carrega base_info.csv.

    Granularidade: 1 linha por (ID_CLIENTE, SAFRA_REF) — cada cliente
    aparece uma vez por mês de referência.
    """
    caminho = CAMINHO_DADOS / "base_info.csv"

    df = pd.read_csv(
        caminho,
        sep=";",
        parse_dates=["SAFRA_REF"],
    )
    return df


def carregar_base_pagamentos_desenvolvimento() -> pd.DataFrame:
    """
    Carrega base_pagamentos_desenvolvimento.csv.

    Granularidade: 1 linha por COBRANÇA (não por cliente-mês — um cliente
    pode ter mais de uma cobrança na mesma SAFRA_REF).

    Contém DATA_PAGAMENTO: é a base que vamos usar pra construir a
    variável target (atraso >= 5 dias).
    """
    caminho = CAMINHO_DADOS / "base_pagamentos_desenvolvimento.csv"

    df = pd.read_csv(
        caminho,
        sep=";",
        parse_dates=[
            "SAFRA_REF",
            "DATA_EMISSAO_DOCUMENTO",
            "DATA_VENCIMENTO",
            "DATA_PAGAMENTO",
        ],
    )
    return df


def carregar_base_pagamentos_teste() -> pd.DataFrame:
    """
    Carrega base_pagamentos_teste.csv.

    Mesma granularidade da base de desenvolvimento, mas SEM a coluna
    DATA_PAGAMENTO — é justamente o que o modelo vai prever (em forma
    de probabilidade).
    """
    caminho = CAMINHO_DADOS / "base_pagamentos_teste.csv"

    df = pd.read_csv(
        caminho,
        sep=";",
        parse_dates=["SAFRA_REF", "DATA_EMISSAO_DOCUMENTO", "DATA_VENCIMENTO"],
    )
    return df


# ---------------------------------------------------------------------------
# O bloco abaixo SÓ roda quando executamos este arquivo diretamente
# (python src/data.py no terminal). Quando outro arquivo faz
# "from src.data import carregar_base_cadastral", este bloco NÃO roda.
# É um teste rápido ("smoke test") pra confirmar que o carregamento
# está funcionando, sem precisar abrir o notebook.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cadastral = carregar_base_cadastral()
    info = carregar_base_info()
    pagamentos_dev = carregar_base_pagamentos_desenvolvimento()
    pagamentos_teste = carregar_base_pagamentos_teste()

    print("base_cadastral:", cadastral.shape)
    print("base_info:", info.shape)
    print("base_pagamentos_desenvolvimento:", pagamentos_dev.shape)
    print("base_pagamentos_teste:", pagamentos_teste.shape)