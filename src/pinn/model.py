"""
src/pinn/model.py
============

"""

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List
# from src.params import FACTOR_SCHEDULER_PINN, MIN_LR_SCHEDULER_PINN, PATIENCE_SCHEDULER_PINN, MIN_DELTA_SCHEDULER_PINN, SCHEDULER_MODE

class PINN(L.LightningModule):
    def __init__(
        self, 
        num_dados_entrada: int,
        camadas_ocultas: List[int],
        funcao_ativacao: nn.Module,
        num_targets: int,
        fun_perda_dados: nn.Module,
        t_max: float = 60.0,
        peso_dados: float = 1.0,
        peso_fisica: float = 1.0,
        num_pontos_fisica: int = 1000,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        k_inicial: float = 0.01 # é um chute 
    ) -> None:
        """
        Define a arquitetura e o passo de treinamento da PINN.

        Parâmetros:
        - num_dados_entrada: número de features de entrada (ex: 1 para 
          tempo)
        - camadas_ocultas: lista de inteiros definindo a quantidade de 
          neurônios por camada
        - funcao_ativacao: objeto da função de ativação do PyTorch (ex:
          nn.Tanh())
        - num_targets: número de saídas do modelo
        - fun_perda_dados: objeto da função de perda (ex: nn.MSELoss())
        - t_max: tempo máximo utilizado para normalização
        - peso_dados: peso da função de perda baseada nos dados reais
        - peso_fisica: peso da função de perda baseada na EDO (física)
        - num_pontos_fisica: número de pontos de colocation aleatórios 
          gerados no treinamento
        - learning_rate: taxa de aprendizado do modelo
        - k_inicial: valor de chute inicial para o parâmetro aprendível 
          da equação

        Retorna:
        - None (inicializa o modelo)
        """

        super().__init__()

        self.save_hyperparameters() 
        self.log_k = nn.Parameter(torch.log(torch.tensor(k_inicial, dtype=torch.float32)))  
        self.learning_rate = learning_rate
        self.num_pontos_fisica = num_pontos_fisica
        self.fun_perda_dados = fun_perda_dados
        self.peso_dados = peso_dados
        self.peso_fisica = peso_fisica
        self.weight_decay = weight_decay
        self.t_max = t_max

        arquitetura = []

        # primeira camada oculta
        arquitetura.append(nn.Linear(num_dados_entrada, camadas_ocultas[0]))
        arquitetura.append(funcao_ativacao)

        # demais camadas ocultas
        for i in range(1, len(camadas_ocultas)):
            arquitetura.append(nn.Linear(camadas_ocultas[i - 1], camadas_ocultas[i]))
            arquitetura.append(funcao_ativacao)

        # camada de saída
        arquitetura.append(nn.Linear(camadas_ocultas[-1], num_targets))

        self.camadas = nn.Sequential(*arquitetura)

    def perda_ponderada_por_tempo(
        self,
        fun_perda: nn.Module,
        N_previsto: torch.Tensor,
        N_obs: torch.Tensor,
        tempos: torch.Tensor
    ) -> torch.Tensor:
        
        """
        Calcula a perda média por tempo, evitando que tempos com mais
        réplicas dominem o gradiente.
        
        Parâmetros:
        - fun_perda: função de perda (MAE, Huber) aplicada por tempo
        - N_previsto: viabilidades previstas pela PINN
        - N_obs: viabilidades observadas
        - tempos: tempos 

        Retorna:
        - perda média entre os tempos únicos
        """
        tempos_unicos = torch.unique(tempos)
        perdas_por_tempo = []

        for t in tempos_unicos:
            mask = (tempos == t).squeeze()
            perda_t = fun_perda(N_previsto[mask], N_obs[mask])
            perdas_por_tempo.append(perda_t)

        return torch.stack(perdas_por_tempo).mean()

    def forward(self, t):
        N_previsto = self.camadas(t)
        return N_previsto

    def training_step(self, batch, batch_idx):
        t_dados, N_dados = batch
        
        t_dados_norm = t_dados / self.t_max 

        t_fisica = (torch.rand(self.num_pontos_fisica, 1)).to(self.device)
        t_fisica.requires_grad = True 

        N_previsto_dados = self(t_dados_norm)
            
        perda_dados = self.perda_ponderada_por_tempo(
            self.fun_perda_dados,
            N_previsto_dados,
            N_dados,
            t_dados
        )
        
        N_previsto_fisica = self(t_fisica)
        
        dN_dt = torch.autograd.grad(
            outputs=N_previsto_fisica, 
            inputs=t_fisica, 
            grad_outputs=torch.ones_like(N_previsto_fisica),
            create_graph=True,
            retain_graph=True
        )[0]

        k = torch.exp(self.log_k)
        residuo = dN_dt + (k * self.t_max * N_previsto_fisica)
        perda_fisica = torch.mean(residuo ** 2)

        t0 = torch.tensor([[0.0]], device=self.device)
        perda_cond_ini = (self(t0) - 1.0) ** 2
        perda_cond_ini = torch.mean(perda_cond_ini) 
        
        perda_total = (self.peso_dados * perda_dados) + (self.peso_fisica * perda_fisica) + perda_cond_ini

        self.log("train_loss", perda_total, prog_bar=True)
        self.log("loss_dados", perda_dados)
        self.log("loss_fisica", perda_fisica)
        self.log("k_estimado", k, prog_bar=True) 

        lr_atual = self.optimizers().param_groups[0]['lr']
        self.log("lr", lr_atual, prog_bar=False)
        
        return perda_total
    
    def validation_step(self, batch, batch_idx):
        t_val, N_val = batch
        N_pred = self(t_val)
        loss_val = F.mse_loss(N_pred, N_val)
        
        self.log("val_loss_cond_ini", loss_val, prog_bar=True)
        return loss_val
    
    def configure_optimizers(self):
        pesos_rede = list(self.camadas.parameters())

        otimizador = torch.optim.Adam([
            {"params": pesos_rede, "weight_decay": self.weight_decay},
            {"params": [self.log_k], "weight_decay": 0.0},
        ], lr=self.learning_rate)

        # scheduler = ReduceLROnPlateau(
        #     otimizador,
        #     mode='min',
        #     factor=FACTOR_SCHEDULER_PINN, 
        #     patience=PATIENCE_SCHEDULER_PINN,
        #     threshold=MIN_DELTA_SCHEDULER_PINN,
        #     threshold_mode=SCHEDULER_MODE,
        #     min_lr=MIN_LR_SCHEDULER_PINN, 
        # )

        return otimizador
