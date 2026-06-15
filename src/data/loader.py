"""
src/data/loader.py
===========

"""

import pandas as pd
from .processing import process_cpa_data_xls, filtra_outliers_mad
from .warner_k import calcular_k_warner
from src.params import CPAS, NOMES_CPAS_DF, CPAS_BINARIOS, CPAS_TERNARIOS
from typing import List, Dict, Union, Optional


def prepara_dataset_pinn() -> pd.DataFrame:
    """
    Orquestra o pipeline de preparação de dados estruturados para o
    modelo PINN. Lê os dados .xls brutos de CPAs (simples/binários 
    e ternários), concatena-os, aplica remoção de outliers usando o 
    filtro MAD e agrupa os dados por condição experimental.

    Retorna:
    - df_tratado: DataFrame consolidado e sem outliers, contendo as
      concentrações, tempo de exposição e as métricas agregadas de
      viabilidade celular (média, mediana, desvio padrão e contagem).
    """

    df_simp_bin = process_cpa_data_xls(
        input_filepath="./data/raw/Single and Binary Data Report.xls",
        valid_cpa_groups=CPAS_BINARIOS,
        base_cpas=CPAS,
        output_filepath="./data/processed/simple_and_binary_data.csv",
    )

    df_ter = process_cpa_data_xls(
        input_filepath="./data/raw/Ternary Data Report.xls",
        valid_cpa_groups=CPAS_TERNARIOS,
        base_cpas=CPAS,
        output_filepath="./data/processed/ternary_data.csv",
    )

    df_completo = pd.concat([df_simp_bin, df_ter], ignore_index=True)
    print(f"df_completo - shape: {df_completo.shape}")
    
    colunas_agrupamento = NOMES_CPAS_DF + ["Exp Time (min)"]

    df_filtrado = filtra_outliers_mad(
        df=df_completo,
        group_cols=colunas_agrupamento,
        target_col="Cell Viab (%)",
        threshold=2.5,
    )

    print(f"df_filtrado - shape: {df_filtrado.shape}")
    print(f"N outliers removidos: {df_completo.shape[0] - df_filtrado.shape[0]}\n")

    # df_tratado = df_filtrado.groupby(colunas_agrupamento).agg(
    #     Mean_Viability=("Cell Viab (%)", "mean"),
    #     Median_Viability=("Cell Viab (%)", "median"),
    #     Std_Viability=("Cell Viab (%)", "std"),
    #     N_samples=("Cell Viab (%)", "count")
    # ).reset_index()

    return df_filtrado


def prepara_df_k_artigo(
    composicoes: Union[List[Dict[str, float]], pd.DataFrame],
    base_cpas: List[str] = ["Gly", "DMSO", "PG", "EG", "FA"],
    output_filepath: Optional[str] = None
) -> pd.DataFrame:
    """
    Estrutura um DataFrame a partir de composições fornecidas, calcula o valor de k 
    para cada linha e exporta o resultado.

    Parâmetros:
    - composicoes: Lista de dicionários ou um DataFrame do Pandas.
    - base_cpas: Lista com os nomes dos CPAs base.
    - output_filepath: Caminho opcional para salvar o .csv.

    Retorna:
    - df_resultados: DataFrame final formatado com os cálculos.
    """

    if isinstance(composicoes, pd.DataFrame):
        df_dados = composicoes.copy()
    elif isinstance(composicoes, list):
        df_dados = pd.DataFrame(composicoes)

    # Garante que o nome da coluna esteja correto
    for cpa in CPAS:
        cpa_col = cpa if cpa in df_dados.columns else f"{cpa} (mol/L)"
        df_dados = df_dados.rename(columns={cpa_col: cpa})

    # Isola misturas únicas
    df_unicos = df_dados[base_cpas].drop_duplicates().reset_index(drop=True)

    k_vals = df_unicos[base_cpas].apply(lambda row: calcular_k_warner(row.to_dict()), axis=1)
    df_unicos["k_artigo"] = k_vals

    colunas_renomeadas = {cpa: f"{cpa} (mol/L)" for cpa in base_cpas}
    df_resultados = df_unicos.rename(columns=colunas_renomeadas)

    if output_filepath:
        df_resultados.to_csv(output_filepath, index=False)

    return df_resultados


def obtem_composicoes_repr(
    composicoes: Union[List[Dict[str, float]], pd.DataFrame],
    seed: int,
    n_quantis: int = 5, 
) -> pd.DataFrame:
    
    df_k_artigo = prepara_df_k_artigo(composicoes)

    labels = ["+" * n for n in range(1, n_quantis+1)]

    df_k_artigo["toxicity_label"] = pd.qcut(
        df_k_artigo["k_artigo"], q=n_quantis, labels=labels
    )
    
    repr_composicoes = (
        df_k_artigo.groupby("toxicity_label", group_keys=False)
        .apply(lambda grupo: grupo.sample(1, random_state=seed))
    ).reset_index(drop=True)

    return repr_composicoes[NOMES_CPAS_DF]
