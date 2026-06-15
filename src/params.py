"""
src/params.py
"""

SEED = 404

NUM_EPOCAS_PINN = 8000

# FACTOR_SCHEDULER_PINN = 0.5
# PATIENCE_SCHEDULER_PINN = 100
# MIN_LR_SCHEDULER_PINN = 1e-6
# MIN_DELTA_SCHEDULER_PINN = 1e-4
# SCHEDULER_MODE = "abs"

MIN_DELTA_EARLY_STOP_PINN = 1e-5
PATIENCE_EARLY_STOP_PINN = 200

N_STARTUP_TRIALS = 10
N_WARMUP_STEPS = 600
N_INTERVAL_STEPS = 100

N_BOOTSTRAP_PINN = 30

CPAS = ["Gly", "DMSO", "PG", "EG", "FA"]

NOMES_CPAS_DF = [
    "Gly (mol/L)",
    "DMSO (mol/L)",
    "PG (mol/L)",
    "EG (mol/L)",
    "FA (mol/L)",
]

CPAS_BINARIOS = [
    "Pos Con",
    "Neg Con",
    "Gly",
    "DMSO",
    "PG",
    "EG",
    "FA",
    "Gly + DMSO",
    "Gly + PG",
    "Gly + EG",
    "Gly + FA",
    "DMSO + PG",
    "DMSO + EG",
    "DMSO + FA",
    "PG + EG",
    "PG + FA",
    "EG + FA",
]

CPAS_TERNARIOS = [
    "Pos Con",
    "Neg Con",
    "Gly + DMSO + PG",
    "Gly + DMSO + EG",
    "Gly + DMSO + FA",
    "Gly + PG + EG",
    "Gly + PG + FA",
    "Gly + EG + FA",
    "DMSO + PG + EG",
    "DMSO + PG + FA",
    "DMSO + EG + FA",
    "PG + EG + FA",
]
