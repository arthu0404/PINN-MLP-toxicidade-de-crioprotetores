from src.data import prepara_dataset_pinn, obtem_composicoes_repr
from src.pinn import funcao_objetivo_multi_pinn, pipeline_k_bootstrap_por_composicao
from src.optimization import cria_estudo_optuna
from src.params import NOMES_CPAS_DF, SEED, N_INTERVAL_STEPS, N_STARTUP_TRIALS, N_WARMUP_STEPS, N_BOOTSTRAP_PINN
from src.vizualization import informa_melhor_trial

def main():
    # 1 - Preparar os datasets
    df_pinn = prepara_dataset_pinn()
    print(df_pinn.head())
    print(f"df_pinn - shape: {df_pinn.shape}\n")


    # 2 - Criação de estudo do Optuna
    NOME_ESTUDO_PINN = "PINN_cpa_toxicity_optuna"
    objeto_de_estudo_pinn = cria_estudo_optuna(
        NOME_ESTUDO_PINN,
        N_STARTUP_TRIALS,
        N_WARMUP_STEPS,
        N_INTERVAL_STEPS
    )


    # 3 - Execução da Otimização
    # 3.1 - Encontrando as composições representativas
    todas_composicoes = df_pinn[NOMES_CPAS_DF]
    composicoes_repr = obtem_composicoes_repr(todas_composicoes, SEED, n_quantis=6)
    df_composicoes_repr = df_pinn.merge(composicoes_repr[NOMES_CPAS_DF], on=NOMES_CPAS_DF, how='inner')

    print(f"\nCompsições representativas: \n{df_composicoes_repr.tail()}\n")

    # 3.2 - Otimizando 
    def funcao_objetivo_parcial_pinn(trial):
        return funcao_objetivo_multi_pinn(trial, df_composicoes_repr)  

    N_TRIALS = 0
    objeto_de_estudo_pinn.optimize(funcao_objetivo_parcial_pinn, N_TRIALS)


    # 3.3 - Resultado da Otimização
    melhor_trial_pinn = informa_melhor_trial(objeto_de_estudo_pinn)


    # 4 - Extração de k por composição
    df_k_pinn = pipeline_k_bootstrap_por_composicao(
        df_dados=df_pinn,
        best_params=melhor_trial_pinn.params,
        n_bootstrap=N_BOOTSTRAP_PINN,
        colunas_agrupamento=NOMES_CPAS_DF, 
    )

if __name__ == "__main__":
    main()