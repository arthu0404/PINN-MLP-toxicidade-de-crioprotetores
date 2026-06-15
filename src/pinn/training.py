"""
src/pinn/training.py
=================

"""

import pandas as pd
import lightning as L
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Optional, Union, List
import numpy as np
from .model import PINN
import optuna
from src.params import NOMES_CPAS_DF, NUM_EPOCAS_PINN
from src.optimization import GlobalStepPruningCallback
from src.params import N_INTERVAL_STEPS, MIN_DELTA_EARLY_STOP_PINN, PATIENCE_EARLY_STOP_PINN
from lightning.pytorch.callbacks.early_stopping import EarlyStopping

import logging
import warnings

logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning, module="lightning.*")

class PINNDataModule(L.LightningDataModule):
    def __init__(
        self,
        tempos_reais: Union[List[float], np.ndarray],
        viabilidade_real: Union[List[float], np.ndarray],
        tempos_teste: Optional[Union[List[float], np.ndarray]] = None,
        viabilidade_teste: Optional[Union[List[float], np.ndarray]] = None, 
        tamanho_lote: int = 32,
        num_trabalhadores: int = 2,
    ) -> None:
        """
        Configura o módulo de dados para encapsular datasets e dataloaders 
        para a PINN.

        Parâmetros:
        - tempos_reais: dados de tempo reais usados para o treinamento
        - viabilidade_real: dados de viabilidade celular reais usados para 
          o treinamento
        - viabilidade_real: dados reais de viabilidade celular usados para 
          avaliação
        - tempos_teste: dados de tempo separados para o teste do modelo
        - viabilidade_teste: dados de viabilidade celular separados para o 
          teste do modelo
        - tamanho_lote: tamanho do batch para os Dataloaders
        - num_trabalhadores: número de workers para o processamento de dados

        Retorna:
        - None (inicializa o objeto)
        """

        super().__init__()
        self.tempos_reais = tempos_reais
        self.viabilidade_real = viabilidade_real
        self.tempos_teste = tempos_teste
        self.viabilidade_teste = viabilidade_teste
        self.tamanho_lote = tamanho_lote
        self.num_trabalhadores = num_trabalhadores

    def setup(self, stage=None):
        t_train = torch.tensor(self.tempos_reais, dtype=torch.float32).view(-1, 1)
        N_train = torch.tensor(self.viabilidade_real, dtype=torch.float32).view(-1, 1)

        if stage == "fit" or stage is None:
            self.dataset_treino = TensorDataset(t_train, N_train)
            
            t_val = torch.tensor([[0.0]], dtype=torch.float32)
            N_val = torch.tensor([[1.0]], dtype=torch.float32)
            self.dataset_val = TensorDataset(t_val, N_val)

        if stage == "test" or stage is None:
            if self.tempos_teste is not None and self.viabilidade_teste is not None:
                t_test = torch.tensor(self.tempos_teste, dtype=torch.float32).view(-1, 1)
                N_test = torch.tensor(self.viabilidade_teste, dtype=torch.float32).view(-1, 1)
                self.dataset_teste = TensorDataset(t_test, N_test)
            else:
                self.dataset_teste = None

    def train_dataloader(self):
        return DataLoader(
            self.dataset_treino, 
            batch_size=self.tamanho_lote,
            num_workers=self.num_trabalhadores,
            persistent_workers=True,
            shuffle=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.dataset_val, 
            batch_size=1,
            num_workers=self.num_trabalhadores,
            persistent_workers=True,
            shuffle=False,
        )

    def test_dataloader(self):
        if self.dataset_teste:
            return DataLoader(
                self.dataset_teste, 
                batch_size=self.tamanho_lote,
                num_workers=self.num_trabalhadores,
                persistent_workers=True,
                shuffle=False,
            )
        return None


def cria_instancia_pinn(
        trial: optuna.trial.Trial, 
        num_dados_entrada: int, 
        num_targets: int
    ) -> PINN:
    """
    Seleciona os hiperparâmetros pelo Optuna e cria uma instância 
      do modelo PINN.

    Parâmetros:
    - trial: objeto trial do Optuna usado para sugerir valores
    - num_dados_entrada: número de features de entrada do modelo
    - num_targets: número de features de saída do modelo

    Retorna:
    - modelo_pinn: modelo construído e parametrizado para avaliação
    """


    lr = trial.suggest_float("taxa_aprendizado", 1e-5, 1e-2, log=True)
    k_inicial = trial.suggest_float("k_inicial", 1e-4, 40.0, log=True)
    num_camadas = trial.suggest_int("num_camadas", 1, 3)
    tipo_funcao_ativacao = trial.suggest_categorical(
        "funcao_ativacao", ["Tanh", "Softplus", "Sigmoid", "SiLU"]
    )

    dict_funcao_ativacao = {
        "Tanh": nn.Tanh(),
        "Softplus": nn.Softplus(),
        "Sigmoid": nn.Sigmoid(),
        "SiLU": nn.SiLU(), 
    }

    funcao_ativacao = dict_funcao_ativacao[tipo_funcao_ativacao]

    camadas_ocultas = []
    for i in range(num_camadas):
        tamanho = trial.suggest_int(f"tamanho_camada_{i}", 16, 128)
        camadas_ocultas.append(tamanho)

    num_pontos_fisica = trial.suggest_int("num_pontos_fisica", 500, 2000, step=100)
    
    tipo_perda_dados = trial.suggest_categorical(
        "funcao_perda_dados", ["MSE", "MAE", "Huber"]
    )

    dict_perda_dados = {
        "MSE": nn.MSELoss(),
        "MAE": nn.L1Loss(),       
        "Huber": nn.HuberLoss()
    }

    funcao_perda_dados = dict_perda_dados[tipo_perda_dados]
    
    peso_dados = trial.suggest_float("peso_dados", 0.1, 5.0, log=True)
    peso_fisica = trial.suggest_float("peso_fisica", 0.1, 5.0, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)

    modelo_pinn = PINN(
        num_dados_entrada=num_dados_entrada,
        camadas_ocultas=camadas_ocultas,
        funcao_ativacao=funcao_ativacao,
        num_targets=num_targets,
        num_pontos_fisica=num_pontos_fisica,
        learning_rate=lr,
        fun_perda_dados=funcao_perda_dados, 
        peso_dados=peso_dados,             
        peso_fisica=peso_fisica,
        weight_decay=weight_decay,
        k_inicial=k_inicial           
    )

    return modelo_pinn

def funcao_objetivo_pinn(
        trial: optuna.trial.Trial, 
        tempos_reais: Union[List[float], np.ndarray], 
        viabilidade_real: Union[List[float], np.ndarray],
        indice_composicao: int
) -> float:
    """
    Constrói as diretrizes de otimização carregando o DataModule, 
      treinando o modelo e extraindo a perda.

    Parâmetros:
    - trial: objeto trial do Optuna
    - tempos_reais: dados reais de tempo usados para avaliação
    - viabilidade_real: dados reais de viabilidade celular usados para 
      avaliação
    - inc_viabilidade_real: dados de incertezas da viabilidade celular
      real

    Retorna:
    - perda_final: valor da perda de treinamento alcançada ao final 
      das épocas
    """
    
    dm = PINNDataModule(
        tempos_reais=tempos_reais,
        viabilidade_real=viabilidade_real,
        tamanho_lote=32,
        num_trabalhadores=2,
    )

    modelo = cria_instancia_pinn(trial, num_dados_entrada=1, num_targets=1)
    
    pruning_callback = GlobalStepPruningCallback(
        trial=trial,
        monitor="train_loss",
        indice_composicao=indice_composicao,
        total_epocas=NUM_EPOCAS_PINN,
        intervalo_report=N_INTERVAL_STEPS
    )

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
        callbacks=[pruning_callback, early_stop_callback]
    )

    try:
        treinador.fit(modelo, dm)
    except optuna.exceptions.TrialPruned:
        raise

    # modelo.eval()
    # with torch.no_grad():
    #     t0 = torch.tensor([[0.0]], device=modelo.device)
    #     erro_cond_ini = (modelo(t0).item() - 1.0) ** 2

    perda_final = treinador.callback_metrics.get("train_loss", torch.tensor(float("inf"))).item()
    
    return perda_final

def funcao_objetivo_multi_pinn(
        trial: optuna.trial.Trial, 
        composicoes_repr: pd.DataFrame
) -> float:
    """

    """

    perdas = []
    grupos_repr = composicoes_repr.groupby(NOMES_CPAS_DF)

    for i, (_, df_grupo) in enumerate(grupos_repr):

        tempos = df_grupo["Exp Time (min)"].values
        viabilidade = df_grupo["Cell Viab (%)"].values

        perda = funcao_objetivo_pinn(trial, tempos, viabilidade, indice_composicao=i)
        perdas.append(perda)
        
        trial.report(perda, step=i)

        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return np.percentile(perdas, 90)