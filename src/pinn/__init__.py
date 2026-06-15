"""
src.pinn
========

Módulo Physics-Informed Neural Network para descoberta de k
"""

from .model import PINN
from .training import funcao_objetivo_multi_pinn
from .pipeline import pipeline_k_bootstrap_por_composicao

__all__ = [
    "PINN",
    "funcao_objetivo_multi_pinn",
]
