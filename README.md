# PINN-MLP-toxicidade-de-crioprotetores
Repositório para a um trabalho que visa prever a toxicidade de misturas de CPAs


```bash
PINN-MLP-toxicidade-de-crioprotetores/
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py         # Carregar CSVs brutos
│   │   └── preprocessing.py  # Limpeza, clipping, média de réplicas
│   ├── pinn/
│   │   ├── __init__.py
│   │   ├── model.py          # Classe PINN (rede + k)
│   │   ├── training.py       # Loop de treinamento com Lightning
│   │   └── pipeline.py       # Loop sobre todas as composições → salva CSV de k
│   ├── mlp/
│   │   ├── __init__.py
│   │   ├── model.py          # Arquitetura MLP
│   │   ├── training.py       # DataModule + Lightning Trainer
│   │   └── pipeline.py       # Treina MLP com os k da PINN
│   └── visualization.py      # Plots (histórico PINN, validação MLP, etc)
├── data/
│   ├── raw/
│   │   ├── dados_simples_e_binarios.csv
│   │   └── dados_ternarios.csv
│   ├── processed/
│   │   ├── dados_tratados.csv
│   │   └── k_pinn.csv        # Output da PINN
│   └── results/
│       └── predicoes_mlp.csv # Output da MLP
├── scripts/
│   ├── 01_run_pinn.py        # Script que executa o pipeline PINN
│   ├── 02_run_mlp.py         # Script que executa o pipeline MLP
│   └── 03_analyze_results.py # Comparação com Warner, métricas
├── docs/
│   ├── relatorio.pdf         # Documento acadêmico principal
│   └── references.bib
├── requirements.txt
├── README.md
└── setup.py
```

Perfeito! Vou descrever em detalhes cada arquivo:

## src/data/

### `loader.py`
**Propósito:** Carregar os CSVs brutos do disco  
**Conteúdo:**
```python
def carregar_dados_brutos(caminho_treino, caminho_teste):
    """Lê CSVs e retorna DataFrames"""
    df_treino = pd.read_csv(caminho_treino)
    df_teste = pd.read_csv(caminho_teste)
    return df_treino, df_teste
```

### `preprocessing.py`
**Propósito:** Limpar e preparar dados para a PINN  
**Conteúdo:**
- `remover_outliers()` — Remove viabilidades < 0 ou > 1.2
- `agrupar_por_composicao()` — Agrupa réplicas e tira média
- `normalizar_tempo()` — Normaliza tempo para [0, 1] (divide por 60)
- `preparar_dataset_pinn()` — Função principal que coordena tudo

**Retorna:** DataFrame com colunas `[Gly, DMSO, PG, EG, FA, Exp_Time_norm, Cell_Viab_mean]`

---

## src/pinn/

### `model.py`
**Propósito:** Definir a arquitetura da PINN  
**Conteúdo:**
```python
class PINN(nn.Module):
    """
    Rede neural que:
    - Recebe t (tempo) como entrada
    - Prediz N(t) (viabilidade celular)
    - Aprende k (taxa de toxicidade) como parâmetro
    """
    
    def __init__(self, ...):
        # Rede MLP para N(t)
        # Parâmetro log_k para garantir k > 0
        
    def forward(self, t):
        # Retorna N(t)
        
    @property
    def k(self):
        # Retorna exp(log_k)
        
    def residuo_ode(self, t):
        # Calcula dN/dt + k*N (deve ser ≈ 0)
```

### `training.py`
**Propósito:** Loop de treinamento com Lightning  
**Conteúdo:**
```python
class PINNLightning(pl.LightningModule):
    """Encapsula PINN para treinar com PyTorch Lightning"""
    
    def __init__(self, pinn, lr, ...):
        # Inicializa PINN
        
    def training_step(self, batch):
        # Calcula perda_dados + perda_fisica
        # Retorna loss total
        
    def configure_optimizers(self):
        # Adam (sem weight_decay em k)
        
class DataModulePINN(pl.LightningDataModule):
    """Carrega dados de uma composição"""
    
    def __init__(self, tempos, viabilidades):
        # Armazena dados
        
    def setup(self, stage):
        # Cria TensorDataset
        
    def train_dataloader(self):
        # Retorna DataLoader com batch_size=4
```

### `pipeline.py`
**Propósito:** Loop que treina PINN para **todas as composições**  
**Conteúdo:**
```python
def treinar_pinn_todas_composicoes(df_preprocessado):
    """
    Para cada composição única em df_preprocessado:
    1. Extrai tempos e viabilidades
    2. Cria PINN + DataModule + Trainer
    3. Treina com Optuna
    4. Salva k estimado
    
    Retorna DataFrame com colunas:
    [Gly, DMSO, PG, EG, FA, k_pinn]
    """
    
    resultados = []
    for composicao_unica in df.groupby([cpa_cols]):
        # ... lógica
        k_descoberto = ...
        resultados.append({...})
    
    df_k = pd.DataFrame(resultados)
    df_k.to_csv('data/processed/k_pinn.csv')
    return df_k
```

---

## src/mlp/

### `model.py`
**Propósito:** Definir arquitetura da MLP  
**Conteúdo:**
```python
class MLP(nn.Module):
    """
    Mapeia composição de CPAs → k
    
    Entrada: [Gly, DMSO, PG, EG, FA] (5 features)
    Saída: k (taxa de toxicidade)
    """
    
    def __init__(self, hidden_sizes=[64, 32]):
        # Camadas com ReLU/Dropout
        
    def forward(self, x):
        # Retorna k predito
```

### `training.py`
**Propósito:** Loop de treinamento da MLP  
**Conteúdo:**
```python
class DataModuleMLPDadosPINN(pl.LightningDataModule):
    """Carrega k descobertos pela PINN"""
    
    def __init__(self, df_k_pinn, test_size=0.2):
        # Separa treino/validação
        # Normaliza features
        
    def train_dataloader(self):
        # Retorna treino
        
    def val_dataloader(self):
        # Retorna validação (ternárias)

class MLPLightning(pl.LightningModule):
    """Treina MLP com PyTorch Lightning"""
    
    def training_step(self, batch):
        # MSE(y_pred, y_real)
        
    def validation_step(self, batch):
        # Calcula erro na validação
```

### `pipeline.py`
**Propósito:** Coordena treinamento da MLP  
**Conteúdo:**
```python
def treinar_mlp(df_k_pinn, config_mlp):
    """
    1. Carrega k descobertos pela PINN
    2. Cria DataModule + MLP
    3. Treina
    4. Avalia nas ternárias
    5. Salva predições
    
    Retorna DataFrame com colunas:
    [Gly, DMSO, PG, EG, FA, k_real, k_mlp_pred, erro]
    """
    
    data_module = DataModuleMLPDadosPINN(df_k_pinn)
    model = MLPLightning(...)
    trainer = pl.Trainer(...)
    trainer.fit(model, data_module)
    
    # Avalia
    df_resultados = model.predict(data_module.test_dataloader())
    df_resultados.to_csv('data/results/predicoes_mlp.csv')
    return df_resultados
```

---

## src/

### `visualization.py`
**Propósito:** Gerar todos os gráficos  
**Conteúdo:**
```python
def plot_pinn_convergencia(k_estimado, k_warner, composicao):
    """Gráfico: história de treinamento + valor final de k"""

def plot_pinn_vs_dados(pinn, tempos, viabilidades):
    """Gráfico: curva N(t) da PINN vs pontos experimentais"""

def plot_mlp_validacao(df_resultados_mlp):
    """Gráfico: k_mlp vs k_real (ternárias)"""

def plot_comparacao_warner(df_k_pinn, df_k_warner):
    """Gráfico: k_pinn vs k_warner (simples/binárias)"""

def plot_distribuicao_erros(df_resultados_mlp):
    """Histograma de erros residuais"""

def gerar_todos_graficos(output_dir='docs/figs'):
    """Gera TODOS os gráficos e salva em output_dir"""
```

---

## scripts/

### `01_run_pinn.py`
**Propósito:** Script executável que roda toda a pipeline PINN  
**Conteúdo:**
```python
if __name__ == '__main__':
    # 1. Carrega dados brutos
    df_treino, df_teste = loader.carregar_dados_brutos(...)
    
    # 2. Pré-processa
    df_prep = preprocessing.preparar_dataset_pinn(df_treino)
    
    # 3. Treina PINN para todas as composições
    df_k_pinn = pinn.pipeline.treinar_pinn_todas_composicoes(df_prep)
    
    # 4. Salva resultado
    print(f"✓ k descobertos salvos em data/processed/k_pinn.csv")
```

**Execução:** `python scripts/01_run_pinn.py`

### `02_run_mlp.py`
**Propósito:** Script que treina MLP usando k da PINN  
**Conteúdo:**
```python
if __name__ == '__main__':
    # 1. Carrega k descobertos pela PINN
    df_k_pinn = pd.read_csv('data/processed/k_pinn.csv')
    
    # 2. Carrega dados de teste (ternárias)
    df_teste = preprocessing.preparar_dataset_pinn(
        loader.carregar_dados_brutos(...)[1]
    )
    
    # 3. Treina MLP
    df_predicoes = mlp.pipeline.treinar_mlp(df_k_pinn, config={...})
    
    # 4. Salva resultado
    print(f"✓ Predições salvas em data/results/predicoes_mlp.csv")
```

**Execução:** `python scripts/02_run_mlp.py`

### `03_analyze_results.py`
**Propósito:** Análise comparativa e geração de gráficos  
**Conteúdo:**
```python
if __name__ == '__main__':
    # 1. Carrega resultados
    df_k_pinn = pd.read_csv('data/processed/k_pinn.csv')
    df_k_warner = pd.read_csv('data/k_warner_referencia.csv')
    df_mlp_pred = pd.read_csv('data/results/predicoes_mlp.csv')
    
    # 2. Calcula métricas
    erro_pinn = calcular_erro_relativo(df_k_pinn, df_k_warner)
    erro_mlp = calcular_erro_relativo(df_mlp_pred, df_teste)
    
    print(f"Erro PINN vs Warner: {erro_pinn:.2%}")
    print(f"Erro MLP (validação ternária): {erro_mlp:.2%}")
    
    # 3. Gera gráficos
    visualization.gerar_todos_graficos()
    
    print(f"✓ Gráficos salvos em docs/figs/")
```

**Execução:** `python scripts/03_analyze_results.py`

---

## Fluxo de Execução

```bash
# Etapa 1: Descobrir k com PINN
python scripts/01_run_pinn.py
# Outputs: data/processed/k_pinn.csv

# Etapa 2: Treinar MLP
python scripts/02_run_mlp.py
# Outputs: data/results/predicoes_mlp.csv

# Etapa 3: Análise e gráficos
python scripts/03_analyze_results.py
# Outputs: docs/figs/*.png
```

---

## Arquivos de Configuração

### `requirements.txt`
```
torch>=2.0
pytorch-lightning>=2.0
pandas
numpy
matplotlib
optuna
scikit-learn
```

### `README.md`
Explicar brevemente como clonar, instalar dependências e executar os 3 scripts.

### `setup.py`
```python
from setuptools import setup, find_packages

setup(
    name='pinn-mlp-toxicidade',
    version='0.1',
    packages=find_packages(),
    install_requires=open('requirements.txt').readlines(),
)
```

---
