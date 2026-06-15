import optuna
from optuna import create_study
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
import lightning as L

def cria_estudo_optuna(
    nome: str,
    n_startup_trials: int = 10,
    n_warmup_steps: int = 500,
    n_interval_steps: int = 100,
) -> optuna.study.Study:
    """
    Inicia ou carrega um ambiente de estudo e armazenamento para o 
      via JournalStorage.

    Parâmetros:
    - nome: nome que batizará tanto o objeto de estudo quanto o arquivo 
      de log

    Retorna:
    - objeto_de_estudo_pinn: o objeto de Study do Optuna pronto para 
      ser executado
    """
    
    log_pinn = f"./data/results/optuna/{nome}.log"
    storage_pinn = JournalStorage(JournalFileBackend(log_pinn, lock_obj=JournalFileOpenLock(log_pinn)))

    objeto_de_estudo_pinn = create_study(
        direction="minimize",
        study_name=nome,
        storage=storage_pinn,
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=n_startup_trials,
            n_warmup_steps=n_warmup_steps,
            interval_steps=n_interval_steps
        )
    )

    return objeto_de_estudo_pinn

class GlobalStepPruningCallback(L.Callback):
    def __init__(
        self, 
        trial: optuna.trial.Trial, 
        monitor: str, 
        indice_composicao: int, 
        total_epocas: int,
        intervalo_report: int = 150
    ):
        
        super().__init__()
        self.trial = trial
        self.monitor = monitor
        self.total_epocas = total_epocas
        self.intervalo_report = intervalo_report
        self.base_step = indice_composicao * total_epocas

    def on_train_epoch_end(self, trainer, pl_module):
        epoca_atual = trainer.current_epoch

        if (epoca_atual % self.intervalo_report != 0) and (epoca_atual != self.total_epocas - 1):
            return
        
        current_score = trainer.callback_metrics.get(self.monitor)
        if current_score is None:
            return
            
        global_step = self.base_step + trainer.current_epoch
        
        self.trial.report(current_score.item(), step=global_step)
        
        if self.trial.should_prune():
            message = f"Trial podado na época {trainer.current_epoch} da composição {self.base_step // self.total_epocas}."
            raise optuna.exceptions.TrialPruned(message)



