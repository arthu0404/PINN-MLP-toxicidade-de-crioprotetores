# class MLPDataModule(L.LightningDataModule):
#     def __init__(
#         self,
#         dataset_treino,
#         dataset_val,
#         dataset_teste,
#         tamanho_lote=32,
#         num_trabalhadores=2,
#     ):
#         super().__init__()

#         self.tamanho_lote = tamanho_lote
#         self.num_trabalhadores = num_trabalhadores
#         self.dataset_treino = dataset_treino
#         self.dataset_val = dataset_val
#         self.dataset_teste = dataset_teste

#     def train_dataloader(self):
#         return DataLoader(
#             self.dataset_treino,
#             batch_size=self.tamanho_lote,
#             num_workers=self.num_trabalhadores,
#             persistent_workers=True,
#             shuffle=True,
#         )

#     def val_dataloader(self):
#         return DataLoader(
#             self.dataset_val,
#             batch_size=self.tamanho_lote * 2,
#             num_workers=self.num_trabalhadores,
#             persistent_workers=True,
#             shuffle=False,
#         )

#     def test_dataloader(self):
#         return DataLoader(
#             self.dataset_teste,
#             batch_size=self.tamanho_lote * 2,
#             num_workers=self.num_trabalhadores,
#             persistent_workers=True,
#             shuffle=False,
#         )