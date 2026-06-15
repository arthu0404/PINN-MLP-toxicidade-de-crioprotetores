"""
GUIA DE IMPORTAÇÕES - Estrutura do Projeto
===========================================

Este arquivo documenta como importar módulos do projeto PINN-MLP
"""

# ============================================================================
# OPÇÃO 1: Importar do subpacote específico (recomendado para produção)
# ============================================================================

# --- PINN ---
from src.pinn import PINN, PipelinePINN, extrair_e_salvar_k
from src.datamodule import PINNDataModule
from src.optimization import cria_estudo_optuna, cria_instancia_pinn

# --- Data ---
from src.data import process_cpa_data_xls


# ============================================================================
# OPÇÃO 2: Importar do pacote principal (mais compacto)
# ============================================================================

from src import (
    PINN,
    PipelinePINN,
    extrair_e_salvar_k,
    PINNDataModule,
    cria_estudo_optuna,
    cria_instancia_pinn,
    process_cpa_data_xls,
)


# ============================================================================
# EXEMPLO: Usar o pipeline
# ============================================================================

import pandas as pd
import sys
from pathlib import Path

# Adicionar src ao path (se necessário)
sys.path.insert(0, str(Path(__file__).parent))

# Carregar dados
df_sim_bin = pd.read_csv("./data/dados_simples_e_binarios.csv")
df_ter = pd.read_csv("./data/dados_ternarios.csv")
df_completo = pd.concat([df_sim_bin, df_ter], ignore_index=True)

# Preprocessar
nomes_cpas = ["Gly (mol/L)", "DMSO (mol/L)", "PG (mol/L)", "EG (mol/L)", "FA (mol/L)"]
df_completo = df_completo[~((df_completo["Cell Viab (%)"] < -0.002) | (df_completo["Cell Viab (%)"] > 1.1))]
df_completo["Cell Viab (%)"] = df_completo["Cell Viab (%)"].clip(lower=0, upper=1.0)
df_tratado = df_completo.groupby(nomes_cpas + ["Exp Time (min)"])["Cell Viab (%)"].mean().reset_index()

# Carregar melhor trial
estudo = cria_estudo_optuna("pinn_cpa_toxicity_optuna")
melhor_trial = estudo.best_trial

# Executar pipeline
from src import extrair_e_salvar_k

df_k = extrair_e_salvar_k(
    df_dados=df_tratado,
    colunas_cpas=nomes_cpas,
    arquivo_saida="./data/k_pinn.csv",
    melhor_trial=melhor_trial,
    num_epocas=3000,
    verbose=True
)

print(df_k.head())


# ============================================================================
# ESTRUTURA DE DIRETÓRIOS
# ============================================================================

"""
src/
├── __init__.py                    ← Importações principais
├── datamodule.py                  ← PINNDataModule
├── model.py                       ← PINN (antigo, considere remover)
├── optimization.py                ← Optuna (cria_estudo_optuna, etc)
├── train.py                       ← (provavelmente vazio)
├── visualization.py               ← (não usado por enquanto)
│
├── data/
│   ├── __init__.py                ← from .loader import process_cpa_data_xls
│   ├── loader.py                  ← process_cpa_data_xls()
│   └── processing.py              ← (vazio por enquanto)
│
├── pinn/
│   ├── __init__.py                ← from .model import PINN, etc
│   ├── model.py                   ← PINN (LightningModule)
│   └── pipeline.py                ← PipelinePINN, extrair_e_salvar_k
│
└── mlp/
    ├── __init__.py                ← (vazio, a ser implementado)
    ├── model.py                   ← (vazio)
    ├── pipeline.py                ← (vazio)
    └── training.py                ← (vazio)
"""


# ============================================================================
# CHECKLIST: O que está onde?
# ============================================================================

# ✅ PINN (Physics-Informed Neural Network)
#   - Classe PINN               → src/pinn/model.py
#   - Pipeline PINN             → src/pinn/pipeline.py
#   - DataModule                → src/datamodule.py

# ✅ Otimização (Optuna)
#   - Criar estudo              → src/optimization.py::cria_estudo_optuna()
#   - Função objetivo           → src/optimization.py::funcao_objetivo_pinn()
#   - Criar instância PINN      → src/optimization.py::cria_instancia_pinn()

# ✅ Data
#   - Carregar XLS brutos       → src/data/loader.py::process_cpa_data_xls()

# 🔧 MLP (a implementar)
#   - Classe MLP                → src/mlp/model.py (vazio)
#   - Pipeline MLP              → src/mlp/pipeline.py (vazio)
#   - DataModule MLP            → src/mlp/training.py (vazio)
