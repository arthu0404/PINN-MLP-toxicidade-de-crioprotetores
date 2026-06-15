"""
src/pinn/pipeline.py
====================

"""

import os 
import numpy as np
import pandas as pd
import torch
import lightning as L
import optuna
from tqdm import tqdm
from typing import Dict, Tuple, List, Union
from joblib import Parallel, delayed

from src.pinn.training import PINNDataModule, cria_instancia_pinn
from src.params import NOMES_CPAS_DF, NUM_EPOCAS_PINN, MIN_DELTA_EARLY_STOP_PINN, PATIENCE_EARLY_STOP_PINN
from lightning.pytorch.callbacks.early_stopping import EarlyStopping

import logging
import warnings

logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning, module="lightning.*")


def treinar_pinn_e_extrair_k(
    tempos: np.ndarray, 
    viabilidades: np.ndarray, 
    best_params: Dict
) -> float:
    """
    Instancia e treina o modelo PINN com uma amostra de dados 
    específica usando os melhores hiperparâmetros encontrados.

    Parâmetros:
    - tempos: array com os dados de tempo (ex: bootstrap)
    - viabilidades: array com os dados de viabilidade correspondentes
    - best_params: dicionário contendo os melhores hiperparâmetros do Optuna

    Retorna:
    - k_estimado: o valor final otimizado do parâmetro físico (toxicidade)
    """

    dm = PINNDataModule(
        tempos_reais=tempos,
        viabilidade_real=viabilidades,
        tamanho_lote=32, 
        num_trabalhadores=2
    )

    trial_fixo = optuna.trial.FixedTrial(best_params)
    modelo = cria_instancia_pinn(trial=trial_fixo, num_dados_entrada=1, num_targets=1)

    early_stop_callback = EarlyStopping(
        monitor="train_loss",
        min_delta=MIN_DELTA_EARLY_STOP_PINN,
        patience=PATIENCE_EARLY_STOP_PINN,
        verbose=False,
        mode="min"
    )

    treinador = L.Trainer(
        max_epochs=NUM_EPOCAS_PINN,
        enable_progress_bar=False,
        logger=False,
        enable_model_summary=False,
        enable_checkpointing=False,
        callbacks=[early_stop_callback]
    )

    treinador.fit(modelo, dm)

    k_estimado = torch.exp(modelo.log_k).item()
    
    return k_estimado


def estimar_incerteza_bootstrap(
    tempos: np.ndarray, 
    viabilidades: np.ndarray, 
    best_params: Dict,
    n_bootstrap: int = 50,
) -> Tuple[float, float, float, float, float, List[float]]:
    """
    Aplica o método de bootstrap para estimar o k e sua incerteza.
    """
    ks = []
    tempos_unicos = np.unique(tempos)
    
    for i in range(n_bootstrap):
        idx_bootstrap = []

        for t in tempos_unicos:
            idx_tempo = np.where(tempos == t)[0]
            idx_sorteados = np.random.choice(
                idx_tempo,
                size=len(idx_tempo),
                replace=True
            )
            idx_bootstrap.extend(idx_sorteados)

        t_boot = tempos[idx_bootstrap]
        v_boot = viabilidades[idx_bootstrap]
        
        k_boot = treinar_pinn_e_extrair_k(t_boot, v_boot, best_params)
        ks.append(k_boot)

    k_mean = np.mean(ks)
    k_median = np.median(ks)
    k_std = np.std(ks)
    k_ic_inferior = np.percentile(ks, 5)   # Limite inferior do IC 90%
    k_ic_superior = np.percentile(ks, 95)  # Limite superior do IC 90%
    
    return k_mean, k_median, k_std, k_ic_inferior, k_ic_superior, ks


def checa_composicoes_processadas(
    file_path: str,
    cols_agrupamento: Union[List[str], None] = None,
) -> set:
    cpas_processados = set()
    if os.path.exists(file_path):
        df_existente = pd.read_csv(file_path)

        if not df_existente.empty:
            for _, linha in df_existente.iterrows():
                composicao = tuple(linha[col] for col in cols_agrupamento)
                cpas_processados.add(composicao)

    return cpas_processados


def _processa_composicao(nome_grupo, df_grupo, best_params, n_bootstrap, colunas_agrupamento, processados):
    composicao = tuple(nome_grupo)
    if composicao in processados:
        return None # Retorna None se já foi processado

    tempos = df_grupo["Exp Time (min)"].values
    viabilidades = df_grupo["Cell Viab (%)"].values

    (k_mean, k_median, k_std, k_low, k_high, ks_lista) = estimar_incerteza_bootstrap(
        tempos, viabilidades, best_params, n_bootstrap
    )

    resultado_dict = {col: val for col, val in zip(colunas_agrupamento, nome_grupo)}
    
    resultado_dict.update({
        "k_mean": k_mean,
        "k_median": k_median,
        "k_std": k_std,
        "k_ic_5%": k_low,
        "k_ic_95%": k_high,
        "k_amostras": str(ks_lista) 
    })
    
    return resultado_dict

def pipeline_k_bootstrap_por_composicao(
    df_dados: pd.DataFrame,
    best_params: Dict,
    n_bootstrap: int = 50,
    colunas_agrupamento: Union[List[str], None] = None,
    n_jobs: int = -1,
    output_file_path: str = "./data/results/k_estimados_pinn.csv"
) -> pd.DataFrame:
    """
    Varre todas as composições únicas de um dataset, executa o bootstrap da PINN 
    em cada grupo e consolida os valores (k) de toxicidade e incertezas em um DataFrame final.
    """
    
    if colunas_agrupamento is None:
        colunas_agrupamento = NOMES_CPAS_DF

    resultados = []
    grupos_repr = df_dados.groupby(colunas_agrupamento)

    os.makedirs(os.path.dirname(output_file_path) or '.', exist_ok=True)

    if os.path.exists(output_file_path):
        processados = checa_composicoes_processadas(output_file_path, colunas_agrupamento)
        print(f"\nComposições já processadas: {len(processados)}\n")

    print(f"Iniciando extração de k por composição ({n_bootstrap} iterações/composição)...")
    
    resultados_brutos = Parallel(n_jobs=n_jobs)(
        delayed(_processa_composicao)(nome_grupo, df_grupo, best_params, n_bootstrap, colunas_agrupamento, processados)
        for nome_grupo, df_grupo in tqdm(grupos_repr, desc="Composições")
    )

    # Filtra os Nones (composições que já haviam sido processadas)
    resultados = [res for res in resultados_brutos if res is not None]

    if not resultados:
        print("Nenhuma nova composição precisou ser processada")
        return pd.read_csv(output_file_path)
    
    df_resultados = pd.DataFrame(resultados)
    escrever_cabecalho = not os.path.exists(output_file_path)

    df_resultados.to_csv(
        output_file_path, 
        mode='a', 
        header=escrever_cabecalho, 
        index=False
    )
    
    return df_resultados