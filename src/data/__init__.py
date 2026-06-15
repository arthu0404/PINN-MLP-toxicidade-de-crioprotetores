"""
src.data
========

Módulo de carregamento e pré-processamento de dados
"""

from .loader import process_cpa_data_xls, prepara_dataset_pinn, obtem_composicoes_repr

__all__ = [
    "process_cpa_data_xls",
    "prepara_dataset_pinn",
    "obtem_composicoes_repr",
]
