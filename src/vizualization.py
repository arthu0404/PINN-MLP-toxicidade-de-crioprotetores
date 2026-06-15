"""
src/vizualization.py
====================


"""

import optuna
import pandas as pd

def informa_melhor_trial(
        objeto_de_estudo: optuna.Study
) -> optuna.trial.FrozenTrial: 
    """
    
    """

    n_trials = len(objeto_de_estudo.trials)
    melhor_trial = objeto_de_estudo.best_trial
    print(f"Melhor trial: {melhor_trial.number} de {n_trials} trials")
    print(f"Menor Perda Total (Loss): {melhor_trial.value}\n")
    print(pd.Series(melhor_trial.params).to_string())

    return melhor_trial