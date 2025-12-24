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
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA

# Parte 2
## 1. Fashion MNIST: Instrucciones generales.


### 1.1. **Prepara los datos**:
#### 1.1.1 Usa la versión reducida del dataset (por PCA, ICA, LDA, etc.).
#### 1.1.2 Si es necesario, vuelve a calcular la reducción con `scikit-learn`.

### 1.2. **Divide el dataset** en conjuntos de entrenamiento y prueba (ej. 80/20).

### 1.3. **Entrena al menos dos modelos supervisados**:
#### 1.3.1 Para clasificación: `LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `RandomForestClassifier`, etc.
#### 1.3.2 Para regresión: `LinearRegression`, `Ridge`, `RandomForestRegressor`, etc.

### 1.4. **Evalúa el rendimiento**:
#### 1.4.1 Clasificación: `accuracy`, `precision`, `recall`, `F1-score`, `confusion_matrix`, `ROC-AUC`.

### 1.5. **Compara resultados**:
#### 1.5.1 Entrena los mismos modelos usando las **features originales** (sin reducción).
#### 1.5.2 Compara el rendimiento con y sin reducción de dimensionalidad.
#### 1.5.3 Usa una tabla o resumen visual.

# Download latest version
path = kagglehub.dataset_download("rajyellow46/wine-quality")
print("\nFiles in path directory:")
for file in os.listdir(path):
    print(file)
df_wq = pd.read_csv(f"{path}/winequalityN.csv")
X_wq = df_wq.drop(columns=["quality", "type"])
y_wq = df_wq["quality"]
# Separar en entrenamiento y prueba
X_train_wq, X_test_wq, y_train_wq, y_test_wq = train_test_split(
    X_wq, y_wq, test_size=0.2, random_state=0, stratify=y_wq
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Imputación y escalado para columnas numéricas
prep = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("scaler", StandardScaler()),
    ]
)
# set_config(transform_output="pandas")
prep.set_output(transform="pandas")
X_train_prep_wq = prep.fit_transform(X_train_wq)
X_test_prep_wq = prep.transform(X_test_wq)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# Inicializamos LDA
# lda = LinearDiscriminantAnalysis()
lda = LinearDiscriminantAnalysis(n_components=2)

lda.set_output(transform="pandas")
# Ajustamos sobre el conjunto de entrenamiento y transformamos el de prueba
X_train_lda_wq = lda.fit_transform(X_train_prep_wq, y_train_wq)
# Aplicamos la misma transformación al conjunto de prueba
X_test_lda_wq = lda.transform(X_test_prep_wq)
