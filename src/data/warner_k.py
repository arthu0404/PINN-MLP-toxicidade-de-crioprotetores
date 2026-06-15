"""
src/data/warner_k.py
====================


"""

import numpy as np
from typing import Dict

ALPHA_N = 9.51

ZETA = {"Gly": 2.95e-4, "DMSO": 6.54e-4, "PG": 0.0, "EG": 0.0, "FA": 8.85e-4}
ALPHA = {"Gly": 1.75, "DMSO": 1.27e-3, "PG": 0.0, "EG": 0.0, "FA": 2.87}
BETA = {"Gly": 6.70e-2, "DMSO": 8.32e-2, "PG": 1.28e-1, "EG": 6.98e-2, "FA": 1.06e-1}

ZETA_IJ = {
    ("Gly", "DMSO"): 0.0, ("Gly", "PG"): 0.0, ("Gly", "EG"): 0.0, ("Gly", "FA"): 0.0,
    ("DMSO", "PG"): 0.0, ("DMSO", "EG"): 0.0, ("DMSO", "FA"): 0.0,
    ("PG", "EG"): 0.0, ("PG", "FA"): 0.0,
    ("EG", "FA"): 0.0
}

ALPHA_IJ = {
    ("Gly", "DMSO"): 0.0, ("Gly", "PG"): 0.0, ("Gly", "EG"): 0.0, ("Gly", "FA"): 0.0,
    ("DMSO", "PG"): 0.0, ("DMSO", "EG"): 0.0, ("DMSO", "FA"): 0.0,
    ("PG", "EG"): 0.0, ("PG", "FA"): 0.0,
    ("EG", "FA"): 0.0
}

BETA_IJ = {
    ("Gly", "DMSO"): 7.99e-2, ("Gly", "PG"): 1.07e-2, ("Gly", "EG"): 3.42e-8, ("Gly", "FA"): 9.33e-4,
    ("DMSO", "PG"): 9.24e-2, ("DMSO", "EG"): 5.66e-9, ("DMSO", "FA"): 6.96e-2,
    ("PG", "EG"): 1.51e-1, ("PG", "FA"): 7.37e-4,
    ("EG", "FA"): 1.27e-1
}

K_EQ = {
    ("Gly", "DMSO"): 1.26e-2, ("Gly", "PG"): 0.0, ("Gly", "EG"): 1.31e-2, ("Gly", "FA"): 1.29e-1,
    ("DMSO", "PG"): 3.21e-2, ("DMSO", "EG"): 0.0, ("DMSO", "FA"): 8.59e-2,
    ("PG", "EG"): 1.63e-1, ("PG", "FA"): 0.0,
    ("EG", "FA"): 5.93e-2
}

COMBINACOES_IJ = [
    ("Gly", "DMSO"), ("Gly", "PG"), ("Gly", "EG"), 
    ("Gly", "FA"), ("DMSO", "PG"), ("DMSO", "EG"),
    ("DMSO", "FA"), ("PG", "EG"), ("PG", "FA"),
    ("EG", "FA")
]


def calcular_k_warner(
        concentracoes: Dict[str, float]
) -> float:
    """
    Calcula a taxa de toxicidade k para uma única mistura usando o 
    modelo de Warner et al. (2022).
    
    Parâmetros:
    - concentracoes: Dicionário contendo as concentrações totais dos CPAs. 
    Ex: {"Gly": 1.0, "DMSO": 0.5, "PG": 0.0, "EG": 0.0, "FA": 0.0}
                     
    Retorna:
    - k_final: O valor calculado da taxa de toxicidade k.
    """

    cpas = ["Gly", "DMSO", "PG", "EG", "FA"]
    
    M_total = {cpa: concentracoes.get(cpa, 0.0) for cpa in cpas}
    M_solto = M_total.copy()
    M_ij = {}

    for i, j in K_EQ.keys():
        par = (i, j)
        K = K_EQ[par]

        if K > 0:
            Mi_T, Mj_T = M_total[i], M_total[j]
            termo_b = (K * Mi_T) + (K * Mj_T) + 1
            termo_radicando = (K**2 * Mi_T**2) + (K**2 * Mj_T**2) - (2 * K**2 * Mi_T * Mj_T) + (2 * K * Mi_T) + (2 * K * Mj_T) + 1
            
            if termo_radicando < 0: 
                termo_radicando = 0.0
            
            M_ij[par] = (termo_b - np.sqrt(termo_radicando)) / (2 * K)
        else:
            M_ij[par] = 0.0
        
        M_solto[i] -= M_ij[par]
        M_solto[j] -= M_ij[par]

        # Evitar NaN
        if M_solto[i] < 0: 
            M_solto[i] = 0.0
        if M_solto[j] < 0: 
            M_solto[j] = 0.0
            
    termo_tox_esp_ind = sum(ZETA[i] * (M_solto[i] ** ALPHA[i]) for i in cpas)
    termo_tox_esp_bin = sum(ZETA_IJ[par] * (M_ij[par] ** ALPHA_IJ[par]) for par in M_ij)
    
    soma_beta_ind = sum(BETA[i] * M_solto[i] for i in cpas)
    soma_beta_bin = sum(BETA_IJ[par] * M_ij[par] for par in M_ij)
    termo_tox_nao_esp = (soma_beta_ind + soma_beta_bin) ** ALPHA_N
    
    return termo_tox_esp_ind + termo_tox_esp_bin + termo_tox_nao_esp