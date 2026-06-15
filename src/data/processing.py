"""
src/data/processing.py
======================

"""

import pandas as pd
import logging
from typing import List, Optional
import numpy as np
from scipy.stats import median_abs_deviation


def process_cpa_data_xls(
    input_filepath: str,
    valid_cpa_groups: List[str],
    base_cpas: List[str],
    output_filepath: Optional[str] = None,
    skiprows: int = 15,
) -> pd.DataFrame:
    """
    Processa arquivos .xls brutos, limpando e estruturando os dados de
    concentração, tempo, temperatura e viabilidade celular.

    Parâmetros:
    - input_filepath: caminho para o arquivo .xls bruto de entrada
    - valid_cpa_groups: lista de rótulos válidos que indicam os grupos
      de CPAs
    - base_cpas: lista com os nomes dos CPAs base (ex: Gly, DMSO, PG)
    - output_filepath: caminho opcional para salvar o .csv processado
      (se None, não salva)
    - skiprows: número de linhas de metadados para pular no início do
      arquivo

    Retorna:
    - df_limpo: DataFrame limpo e estruturado com as concentrações
      ajustadas
    """
    try:
        # Lê apenas as 4 primeiras colunas e remove linhas completamente vazias
        df = pd.read_excel(input_filepath, skiprows=skiprows, usecols=[0, 1, 2, 3])
        df = df.dropna(how="all")
    except FileNotFoundError:
        logging.error(f"Arquivo não encontrado: {input_filepath}")
        raise

    dados = {cpa: [] for cpa in base_cpas}
    dados.update({"Exp Time (min)": [], "Temp (°C)": [], "Cell Viab (%)": []})

    cpas_ativos = []

    for row in df.itertuples(index=False):
        valor_coluna = str(row[0]).strip()

        if valor_coluna in valid_cpa_groups:
            cpas_ativos = valor_coluna.split(" + ")
            continue

        if valor_coluna == "Max Conc" or not cpas_ativos:
            continue

        max_conc = float(valor_coluna)
        num_cpas = len(cpas_ativos)

        if "Neg Con" in cpas_ativos:
            continue

        for c_cpa in base_cpas:
            if "Pos Con" in cpas_ativos:
                dados[c_cpa].append(0.0)
            elif c_cpa in cpas_ativos:
                dados[c_cpa].append(max_conc / num_cpas)
            else:
                dados[c_cpa].append(0.0)

        dados["Exp Time (min)"].append(row[1])
        dados["Temp (°C)"].append(row[2])
        dados["Cell Viab (%)"].append(row[3])

    df_limpo = pd.DataFrame(dados)

    colunas_renomeadas = {cpa: f"{cpa} (mol/L)" for cpa in base_cpas}
    df_limpo = df_limpo.rename(columns=colunas_renomeadas)

    # Exportação:
    if output_filepath:
        df_limpo.to_csv(output_filepath, index=False)
        logging.info(f"Dados estruturados salvos em: {output_filepath}")

    return df_limpo


def filtra_outliers_mad(
    df: pd.DataFrame,
    group_cols: List[str],
    target_col: str = "Cell Viab (%)",
    threshold: float = 3.0,
) -> pd.DataFrame:
    """
    Aplica o filtro de Desvio Absoluto da Mediana (MAD) para remover outliers
    de viabilidade celular.

    Parâmetros:
    - df: DataFrame contendo os dados.
    - group_cols: Lista de colunas usadas para agrupar as réplicas.
    - target_col: Nome da coluna contendo a variável dependente.
    - threshold: Limiar do Z-score robusto. Foi utilizadao 3.0 por padrão.

    Retorna:
    - df_filtrado: DataFrame sem as linhas identificadas como outliers.
    """

    def _apply_mad(grupo: pd.DataFrame) -> pd.DataFrame:
        valores = grupo[target_col]
        n = len(valores)

        if n < 3:
            return grupo

        mad_val = median_abs_deviation(valores, scale="normal")

        # Os valores são iguais
        if mad_val == 0:
            return grupo

        mediana = valores.median()
        z_scores_robustos = np.abs(valores - mediana) / mad_val

        return grupo[z_scores_robustos <= threshold]

    df_filtrado = df.groupby(group_cols).apply(_apply_mad).reset_index(level=group_cols)

    return df_filtrado


