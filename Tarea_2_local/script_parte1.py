#!/usr/bin/env python3

"""Tarea 2: KaggleHub - Descarga de datasets y carga en Pandas
- Descarga un dataset de KaggleHub.
- Carga el dataset en un DataFrame de Pandas.
- Estandariza las variables numéricas y codifica las categóricas.
- Aplica PCA para reducir la dimensionalidad a 2 componentes.
- Reporta el número de componentes retenidos y el porcentaje de varianza explicada.
"""


import os
import kagglehub
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA


DATA_NAME = "ujjwalchowdhury/energy-efficiency-data-set"
### 5.1 Descarga el dataset indicado desde kaggle
path = kagglehub.dataset_download(DATA_NAME)
print("-- Archivos en el directorio --")
for file in os.listdir(path):
    print(file)

### 5.2. Carga los datos en un notebook (pandas) e inspecciona su forma (filas × columnas).
df_ee = pd.read_csv(f"{path}/energy_efficiency_data.csv")

### 5.3 Estandarizar
# Crea variables de entrada
X_ee = df_ee.drop(columns=["Heating_Load", "Cooling_Load"])
y_heating_ee = df_ee["Heating_Load"]
y_cooling_ee = df_ee["Cooling_Load"]
# Separar en entrenamiento y test
(
    X_train_ee,
    X_test_ee,
    y_train_heating_ee,
    y_test_heating_ee,
    y_train_cooling_ee,
    y_test_cooling_ee,
) = train_test_split(
    X_ee, y_heating_ee, y_cooling_ee, test_size=0.2, random_state=0
)
# Columnas numéricas y categóricas
num_cols = [
    "Relative_Compactness",
    "Surface_Area",
    "Wall_Area",
    "Roof_Area",
    "Overall_Height",
    "Glazing_Area",
]
ncat_cols = [
    "Orientation",
    "Glazing_Area_Distribution",
]
# Preprocesamiento de datos
prep = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), ncat_cols),
    ]
)
prep.set_output(transform="pandas")
X_train_prep_ee = prep.fit_transform(X_train_ee)
X_test_prep_ee = prep.transform(X_test_ee)

### 5.4. Aplica la técnica de reducción solicitada.
pca_2 = PCA(n_components=2).set_output(transform="pandas")
X_train_pca_ee = pca_2.fit_transform(X_train_prep_ee)
X_test_pca_ee = pca_2.transform(X_test_prep_ee)

### 5.5 Reporte
#### 5.5.1 Componentes retenidos
print(f"Componentes retenidos: {pca_2.n_components_}")
#### 5.5.2 Porcentaje de varianza explicada (o criterio equivalente)
print(f"Varianza explicada: {pca_2.explained_variance_ratio_}")
#### 5.5.3 Gráfico de las componentes retenidas

plt.plot(
    X_train_pca_ee.iloc[:, 0], X_train_pca_ee.iloc[:, 1], "o", label="train"
)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.legend()
plt.show()
#
