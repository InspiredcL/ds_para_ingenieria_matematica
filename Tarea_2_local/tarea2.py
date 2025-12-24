
# ---
# # <center>Parte 1</center>
# ---
# 

# ---
# 
# ## 1. Fashion MNIST: Instrucciones generales.
# 


# El dataset Fashion-MNIST contiene 70,000 imágenes en escala de grises de 28x28 píxeles (60,000 para entrenamiento y 10,000 para prueba), representando artículos de ropa y accesorios en 10 clases (como camisetas, pantalones, zapatos, etc.). Cada fila incluye una etiqueta (label) y 784 valores de píxeles (0-255) que indican la intensidad de cada píxel. Es un reemplazo del clásico MNIST, diseñado para evaluar algoritmos de aprendizaje automático en un contexto más desafiante.
# 


# [Referencia](https://www.kaggle.com/datasets/zalando-research/fashionmnist)
# 


# ### 1.1. Descarga el dataset indicado desde Kaggle.
# Descargamos el dataset y listamos los archivos para conocer el nombre de los
# datos necesarios.

import os
import kagglehub

# Download latest version
path = kagglehub.dataset_download("zalando-research/fashionmnist")
print(f"-- Archivos en el directorio -- {path}")
for file in os.listdir(path):
    print(file)


# Podemos observar que la carpeta, además de los CSV, contiene archivos con
# nombres como `*-ubyte`. Estos son los archivos de datos originales de Fashion
# MNIST en el formato binario clásico (el mismo que usa el MNIST original para
# mantener la compatibilidad).


# ### 1.2. Carga los datos en un notebook (pandas) e inspecciona su forma (filas × columnas).

# Carga.


import pandas as pd

df_train_fm = pd.read_csv(f"{path}/fashion-mnist_train.csv")
df_test_fm = pd.read_csv(f"{path}/fashion-mnist_test.csv")

df_resumen_dict = pd.DataFrame(
    {
        "Dimensiones": [df_train_fm.shape, df_test_fm.shape],
    },
    index=["Conjunto de Entrenamiento", "Conjunto de Prueba"],
)
df_resumen_dict

# ### 1.3 Estandarizar.
# Estandariza las variables numéricas cuando corresponda `(StandardScaler)`.
# No Aplica.

# ### 1.4. Aplica la técnica de reducción solicitada: _PCA_.

# Separar variables (X) y etiquetas (y).

X_train_fm = df_train_fm.drop(columns=["label"])
y_train_fm = df_train_fm["label"]  # Etiquetas
X_test_fm = df_test_fm.drop(columns=["label"])
y_test_fm = df_test_fm["label"]

# Considerando que los valores de los píxeles se encuentran en el rango acotado
# de 0 a 255, esto sugiere que `MinMaxScaler` podría ser una técnica de escalado
# apropiada.
# 
# > La elección óptima de la técnica de escalado puede depender del algoritmo de machine learning final que se seleccione, ya que la sensibilidad a la escala varía entre modelos. Sin embargo, `MinMaxScaler` es una opción inicial común y adecuada para datos con rangos acotados como los valores de píxeles.


# Importar las herramientas necesarias
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

# Crear el pipeline de escalado y PCA
pipeline_pca = Pipeline(
    [
        ("scaler", MinMaxScaler(feature_range=(0, 1))),
        (
            "pca",
            PCA(n_components=0.95),
        ),
    ]
)
pipeline_pca.set_output(transform="pandas")

# # Input
# pipeline_pca.n_features_in_
# # pipeline_pca.feature_names_in_
# pipeline_pca.get_params()


# <u>**Obs:**</u> El valor por defecto del parámetro `feature_range` es (0,1) por lo ponemos para revisión rápida.

# Modelo transformado


# Aplicar el pipeline a los datos de entrenamiento y prueba
X_train_fm_pca = pipeline_pca.fit_transform(X_train_fm)
X_test_fm_pca = pipeline_pca.transform(X_test_fm)


X_train_minmax = pipeline_pca.named_steps["scaler"].transform(X_train_fm)
X_test_minmax = pipeline_pca.named_steps["scaler"].transform(X_test_fm)

# ### 1.5. Reporte.

# #### 1.5.1. Componentes detenidos.
# Verificar el número de componentes retenidos y la varianza explicada
pca_model = pipeline_pca.named_steps["pca"]
print(f"Componentes principales retenidas: {pca_model.n_components_}")


# #### 1.5.2. Porcentaje de varianza explicada (o criterio equivalente).
print(
    f"Varianza explicada acumulada: {sum(pca_model.explained_variance_ratio_):.2f}"
)

# #### 1.5.3. Visualización.
# Visualizamos las 2 primeras componentes.


from matplotlib import pyplot as plt

# Visualización de la proyección PCA
plt.figure(figsize=(10, 8))
scatter = plt.scatter(
    X_train_fm_pca["pca0"],
    X_train_fm_pca["pca1"],
    c=y_train_fm,
    cmap="tab10",
    alpha=0.7,
)
plt.colorbar(scatter, label="Etiqueta")
plt.title("Proyección PCA (2D)")
plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.show()

# Algunos grupos se notan mas definidos que otros por ejemplo pantalones y sandalias, esto se puede deber a que 188 componentes es un número aun considerable con respecto al número original de variables 784 y esto sugiere que los datos tienen una estructura copmpleja y que las variables originales están correlacionaadas pero la información entregada por estas no es redundante.

# Graficar la varianza explicada por cada componente:


import numpy as np

# Cálculo de varianza acumulada
varianza_acumulada = np.cumsum(pca_model.explained_variance_ratio_)

# Encontrar el número mínimo de componentes que alcanza al menos el 95% de varianza
n_componentes_95 = (
    np.argmax(varianza_acumulada >= 0.95) + 1
)  # +1 porque los índices empiezan en 0

# Graficar
plt.figure(figsize=(10, 6))
plt.plot(varianza_acumulada, marker="o")
plt.axhline(y=0.95, color="r", linestyle="--", label="95% Varianza")
plt.axvline(
    x=float(n_componentes_95),
    color="g",
    linestyle="--",
    label=f"{n_componentes_95} componentes",
)
plt.scatter(
    n_componentes_95 - 1,
    varianza_acumulada[n_componentes_95 - 1],
    color="black",
)  # punto de intersección
plt.text(
    float(n_componentes_95),
    0.85,
    f"{n_componentes_95} comp.",
    fontsize=10,
    color="green",
)
plt.xlabel("Número de Componentes")
plt.ylabel("Varianza Acumulada")
plt.title("Curva de varianza explicada")
plt.legend()
plt.grid()
plt.show()


# #### 1.5.4. Una breve conclusión (2-3 frases) sobre si la proyección revela estructura o correlaciones.


# ---
# 
# ## 2. Human activity recognition smartphones dataset: Instrucciones generales.
# 


# El dataset fue construido a partir de grabaciones de 30 participantes que realizaron actividades de la vida diaria (ADL) mientras llevaban un smartphone en la cintura con sensores inerciales integrados. El objetivo es clasificar las actividades en una de las seis categorías realizadas.
# 


# Ahora procedemos a separar los datos de entrada para evitar fuga de datos, la cual podría causar problemas en el modelo a aplicar, en este caso usamos drop en vez de pop ya que queremos mantener el conjunto de datos original.
# 


# Veamos las primeras 5 imágenes.
# 


# [Referencia](https://www.kaggle.com/datasets/uciml/human-activity-recognition-with-smartphones/data)
# 


# %conda install ipykernel notebook jupyterlab
# %conda update ipykernel notebook jupyterlab


# ### 2.1. Descarga del dataset.
# 


# Descargar el dataset desde Kaggle
# 


import os
import kagglehub

path = kagglehub.dataset_download(
    "uciml/human-activity-recognition-with-smartphones"
)
print("-- Archivos en el directorio --")
for file in os.listdir(path):
    print(file)


# ### 2.2. Carga los datos en un notebook (pandas) e inspecciona su forma (filas × columnas).


import pandas as pd

df_train_har = pd.read_csv(f"{path}/train.csv")
df_test_har = pd.read_csv(f"{path}/test.csv")

# Forma.

print(f"Dimensiones del conjunto de entrenamiento: {df_train_har.shape}")
print(f"Dimensiones del conjunto de prueba: {df_test_har.shape}")

# ### 2.3. Estandarización: _Scaler_.

# #### 2.3.1. Separar el dataset.

# Al separar los datos de entrada y la etiqueta consideramos solo los datos de los sensores y dejamos como etiqueta la actividad, desechando el identificador de ccada sujeto suponiendo que queremos identificar la actividad solamente en base a las mediciones de los sensores y asi evitamos introducir ruido en nuestro objetivo..


# Separar variables (X) y etiquetas (y)
X_train_har = df_train_har.drop(columns=["Activity", "subject"])
y_train_har = df_train_har["Activity"]
X_test_har = df_test_har.drop(columns=["Activity", "subject"])
y_test_har = df_test_har["Activity"]


# # Resumen estadístico general
# stats_summary = X_train_har.describe().T  # Transponer para facilitar la lectura
# stats_summary["kurtosis"] = X_train_har.kurtosis()
# stats_summary["skewness"] = X_train_har.skew()
# stats_summary.head()


# Importar las herramientas necesarias
from sklearn.discriminant_analysis import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Crear el pipeline de escalado y PCA
pipeline_pca = Pipeline(
    [
        ("scaler", StandardScaler()),
        (
            "pca",
            PCA(),
        ),
    ]
)
pipeline_pca.set_output(transform="pandas")


# pipeline_pca.named_steps["scaler"]
# len(pipeline_pca)


# #### 2.3.2 _Scaler_.

# Escalar las variables numéricas
scaler_har = pipeline_pca.named_steps["scaler"]
X_train_scaled_har = scaler_har.fit_transform(X_train_har)
X_test_scaled_har = scaler_har.transform(X_test_har)

# ### 2.4. Aplica la técnica de reducción solicitada: _ICA y PCA_.

# #### 2.4.1 _PCA_.

# Escalamos las variables y aplicamos PCA sin parámetros

# Aplicar PCA
# pca_har = PCA()
X_train_pca_har = pipeline_pca.fit_transform(X_train_scaled_har)
X_test_pca_har = pipeline_pca.transform(X_test_scaled_har)


# X_train_pca_har

# En base a que cada muestra tiene 561 variables, mostraremos las primeras 20
# para ver que tan pronunciado es el codo de nuestro gráfico.
# 


import matplotlib.pyplot as plt

# Scree plot limitado a las primeras n=20 componentes
n = 20
plt.figure(figsize=(10, 6))
plt.plot(
    range(1, n + 1),
    pipeline_pca.named_steps["pca"].explained_variance_ratio_[:n],
    marker="o",
    linestyle="--",
)
plt.title(f"Scree Plot (primeras {n} componentes)")
plt.xlabel("Número de componentes principales")
plt.ylabel("Varianza explicada")
plt.xticks(range(1, n + 1))
plt.grid()
plt.show()


# Notamos que, a partir de la componente 9 estas comienzan a aportar menos del
# 1% de la varianza, lo cual nos dice que es sensato utilizar 10 componentes
# tal como lo haremos en ICA.


# pipeline_pca.get_params()


# pca = PCA(n_components=10)
pipeline_pca.set_params(pca__n_components=10)
X_train_pca_har = pipeline_pca.fit_transform(X_train_scaled_har)
# Varianza explicada acumulada por PCA
varianza_acumulada = pipeline_pca.named_steps[
    "pca"
].explained_variance_ratio_.cumsum()
print(
    f"Varianza explicada acumulada por las 10 componentes (PCA): {varianza_acumulada[-1]:.4f}"
)


# len(pipeline_pca.named_steps["pca"].explained_variance_ratio_[0:10])
# pipeline_pca.named_steps["pca"].explained_variance_ratio_[0:10]


# #### 2.4.2. _ICA_


# Aplicamos ahora Independent component analysis.


import numpy as np
from sklearn.decomposition import FastICA

# Aplicar ICA (10 componentes)
ica = FastICA(n_components=10, random_state=0).set_output(transform="pandas")
X_train_har_ica = ica.fit_transform(X_train_scaled_har)
# Calcular la correlación entre las componentes independientes (ICA)
correlacion_ica = np.corrcoef(X_train_har_ica.T)
print("Correlación promedio entre las componentes independientes (ICA):")
print(np.abs(correlacion_ica).mean())


# Esta correlación promedio de 0.1 nos indica que las componentes son
# independientes pero existe una pequeña relación entre ellas, o sea son casi
# independientes.


X_train_har_ica


# ### 2.5. Reporte.

# #### 2.5.1. Componentes detenidos.

# Componentes PCA.
pca.n_components_


# Componentes ICA.
ica.get_params()["n_components"]


# #### 2.5.2. Porcentaje de varianza explicada (o criterio equivalente).

# pca.explained_variance_ratio_[:n] * 100
pca.explained_variance_ratio_.cumsum()[-1] * 100


# Calcular la correlación entre las componentes independientes (ICA)
correlacion_ica = np.corrcoef(X_train_har_ica.T)
mean_correlacion_ica = np.abs(correlacion_ica).mean()
print("Correlación promedio entre las componentes independientes (ICA):")
print(mean_correlacion_ica)


# #### 2.5.3. Visualización.

# ##### 2.5.3.1. _Comparación_

# Comparamos PCA e ICA.

# Visualización de las primeras dos componentes de PCA e ICA
plt.figure(figsize=(12, 6))

# Proyección PCA
plt.subplot(1, 2, 1)
plt.scatter(
    X_train_pca_har["pca0"],
    X_train_pca_har["pca1"],
    alpha=0.7,
    c=y_train_har.astype("category").cat.codes,
    cmap="tab10",
)
plt.title("Proyección PCA (2D)")
plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")

# Proyección ICA
plt.subplot(1, 2, 2)
plt.scatter(
    X_train_har_ica["fastica0"],
    X_train_har_ica["fastica1"],
    alpha=0.7,
    c=y_train_har.astype("category").cat.codes,
    cmap="tab10",
)
plt.title("Proyección ICA (2D)")
plt.xlabel("Componente Independiente 1")
plt.ylabel("Componente Independiente 2")

plt.tight_layout()
plt.show()


# ##### 2.5.3.2. Secuencial

# Probamos juntas.

# Escalar los datos
scaler_har = StandardScaler()
X_scaled = scaler_har.fit_transform(X_train_har)

# Aplicar PCA para reducir dimensiones
pca = PCA(n_components=10)  # Reducir a 10 componentes principales
X_pca = pca.fit_transform(X_scaled)

# Varianza explicada acumulada por PCA
varianza_acumulada = pca.explained_variance_ratio_.cumsum()
print(
    f"Varianza explicada acumulada por las 10 componentes (PCA): {varianza_acumulada[-1]:.4f}"
)

# Aplicar ICA sobre las componentes principales de PCA
ica = FastICA(n_components=10, random_state=42)
X_ica = ica.fit_transform(X_pca)

# Calcular la correlación entre las componentes independientes (ICA)
correlacion_ica = np.corrcoef(X_ica.T)
print("Correlación promedio entre las componentes independientes (ICA):")
print(np.abs(correlacion_ica).mean())

# Visualización de las primeras dos componentes de ICA
plt.figure(figsize=(8, 6))
plt.scatter(
    X_ica[:, 0],
    X_ica[:, 1],
    alpha=0.7,
    c=y_train_har.astype("category").cat.codes,
    cmap="tab10",
)
plt.title("Proyección ICA (2D) después de PCA")
plt.xlabel("Componente Independiente 1")
plt.ylabel("Componente Independiente 2")
plt.grid()
plt.show()


# #### 2.5.4. Una breve conclusión (2-3 frases) sobre si la proyección revela estructura o correlaciones.


# La proyección mostrada por PCA muestra mayor claridad y separación de los grupos, mientras que cuando aplicamos las 2, o sea PCA seguido de ICA los resultados no son muy satisfactorios.


# ---
# 
# ## 3. Wine quality: Instrucciones generales.
# 


# ### 3.1. Descarga el dataset indicado desde Kaggle.
# 


import os
import kagglehub

# Download latest version
path = kagglehub.dataset_download("rajyellow46/wine-quality")
print("\nFiles in path directory:")
for file in os.listdir(path):
    print(file)


# #### 3.2. Carga los datos en un notebook (`pandas`) e inspecciona su forma _(filas × columnas)_.

# Carga

import pandas as pd

df_wq = pd.read_csv(f"{path}/winequalityN.csv")


# df_wq


# Forma del DataFrame

print(
    f"Numero de filas: {df_wq.shape[0]}, Numero de columnas: {df_wq.shape[1]}"
)


# Ver resumen de valores nulos por columna
print(df_wq.isnull().sum())


# ### 3.3. Estandariza las variables numéricas cuando corresponda (`StandardScaler`).

# Separar variables (X) y etiquetas (y)

X_wq = df_wq.drop(columns=["quality"])
y_wq = df_wq["quality"]


# X_wq["type"].value_counts()
# "white" : 4898, "red" : 1599
# y_wq.value_counts()
# "6" : 2836, "5" : 2138, "7" : 1079, "4" : 216, "8" : 193, "3" : 30, "9" : 5


# Ahora separamos en entrenamiento y prueba las variables anteriores

from sklearn.model_selection import train_test_split

# Separar en entrenamiento y prueba
X_train_wq, X_test_wq, y_train_wq, y_test_wq = train_test_split(
    X_wq, y_wq, test_size=0.2, random_state=0, stratify=y_wq
)

# Definimos columnas
numeric_cols = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]

categorical_cols = ["type"]


# Definimos los pipelines y transformers


from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Imputación y escalado para columnas numéricas
num_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("scaler", StandardScaler()),
    ]
)
# Codificación para columnas categóricas
cat_pipeline = Pipeline(
    steps=[("encoder", OneHotEncoder(drop="first", sparse_output=False))]
)

# Combinar las transformaciones
prep = ColumnTransformer(
    transformers=[
        ("num", num_pipeline, numeric_cols),
        ("cat", cat_pipeline, categorical_cols),
    ]
)


# Aplicamos standard scaler

# set_config(transform_output="pandas")

prep.set_output(transform="pandas")
X_train_prep_wq = prep.fit_transform(X_train_wq)
X_test_prep_wq = prep.transform(X_test_wq)


# ### 3.4. Aplica la técnica de reducción solicitada.

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# Inicializamos LDA
# lda = LinearDiscriminantAnalysis()
lda = LinearDiscriminantAnalysis(n_components=2)

lda.set_output(transform="pandas")
# Ajustamos sobre el conjunto de entrenamiento y transformamos el de prueba
X_train_lda = lda.fit_transform(X_train_prep_wq, y_train_wq)
# Aplicamos la misma transformación al conjunto de prueba
X_test_lda = lda.transform(X_test_prep_wq)


# ### 3.5. Reporta en tu notebook:

# #### 3.5.1. **Número de componentes** retenidos.

len(lda.explained_variance_ratio_)


# #### 3.5.2. **Porcentaje de varianza explicada** (o criterio equivalente).


lda.explained_variance_ratio_


# porcentaje de varianza explicada total
varianza_total = sum(lda.explained_variance_ratio_)
print(
    f"Porcentaje de varianza explicada total por LDA: {varianza_total*100:.2f}%"
)


# #### 3.5.3. Una **visualización 2-D** o 3-D (scatter) coloreada con la etiqueta disponible, si existe.

# X_train_lda


from matplotlib import pyplot as plt

# Visualización de la proyección LDA, coloreando por tipo de vino
plt.figure(figsize=(10, 6))
plt.scatter(
    X_train_lda["lineardiscriminantanalysis0"],
    X_train_lda["lineardiscriminantanalysis1"],
    c=y_train_wq,
    cmap="viridis",
    alpha=0.7,
)
plt.title("Proyección LDA (2D)")
plt.xlabel("Componente Lineal 1")
plt.ylabel("Componente Lineal 2")
plt.colorbar(label="Calidad del Vino")
plt.grid()
plt.show()

# #### 3.5.4. Una breve conclusión (2-3 frases) sobre si la proyección revela estructura o correlaciones.

# No revela


# Reportar número de componentes retenidos
print(f"Número de componentes retenidos: {lda.n_components}")


# ---
# 
# ## 4. Credit card fraud: Instrucciones generales.
# 


# %pip install -U umap-learn
# %conda install -U umap-learn


# ### 4.1. Descarga el dataset indicado desde Kaggle.
# 


import os
import kagglehub

# Download latest version
path = kagglehub.dataset_download("mlg-ulb/creditcardfraud")
print("-- Archivos en el directorio --")
for file in os.listdir(path):
    print(file)


# ### 4.2. Carga los datos en un notebook (pandas) e inspecciona su forma (filas × columnas).
# 


# Carga.
# 


import pandas as pd

df_ccf = pd.read_csv(f"{path}/creditcard.csv")


# Forma.
# 


# Revisar el tamaño del conjunto de datos
df_ccf.shape


# df_ccf


# ### 4.3. Estandarización.
# 


# Comenzamos separando las etiquetas de las características
# 


# Separar etiquetas
X_ccf = df_ccf.drop(columns="Class")
y_ccf = df_ccf["Class"]


# En este caso usamos un muestreo estratificado en la variable `Class` ya que
# estas clasificaciones no están balanceadas.
# 


porcentaje_0 = (y_ccf.value_counts()[0] / (y_ccf.value_counts().sum())) * 100
porcentaje_1 = (y_ccf.value_counts()[1] / (y_ccf.value_counts().sum())) * 100
print(f"Porcentaje de transacciones normales: {porcentaje_0:.2f}%")
print(f"Porcentaje de transacciones fraudulentas: {porcentaje_1:.2f}%")


# Separar en conjunto de entrenamiento y prueba


from sklearn.model_selection import train_test_split

# Separar en conjunto de entrenamiento y prueba
X_train_ccf, X_test_ccf, y_train_ccf, y_test_ccf = train_test_split(
    X_ccf, y_ccf, test_size=0.3, random_state=0, stratify=y_ccf
)


# X_train_ccf.columns
# X_test_ccf.columns


# X_train_ccf.shape, X_test_ccf.shape


# Solamente aplicamos la estandarización a time y amount ya que el
# resto de variables fué obteninda mediante una reducción de dimensionalidad
# mediante PCa por ende se le pudo o no aplicar la estandarización.
# 


# X_train_ccf[["Time", "Amount"]]
X_train_ccf


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler


ct = ColumnTransformer(
    transformers=[
        ("scaler", StandardScaler(), ["Time", "Amount"]),
    ],
    remainder="passthrough",
).set_output(transform="pandas")
X_train_scaled_ccf = ct.fit_transform(X_train_ccf)
X_test_scaled_ccf = ct.transform(X_test_ccf)
# X_train_scaled_ccf


# # Estandarizar solo 'Time' y 'Amount'
# scaler_ccf = StandardScaler().set_output(transform="pandas")
# X_train_scaled_ccf = X_train_ccf.copy()
# X_test_scaled_ccf = X_test_ccf.copy()
# X_train_scaled_ccf[["Time", "Amount"]] = scaler_ccf.fit_transform(
#     X_train_ccf[["Time", "Amount"]]
# )
# X_test_scaled_ccf[["Time", "Amount"]] = scaler_ccf.transform(
#     X_test_ccf[["Time", "Amount"]]
# )


X_train_scaled_ccf


X_train_scaled_ccf.shape, X_test_scaled_ccf.shape


# ### 4.4. Aplica la técnica de reducción solicitada: _t-SNE y UMAP_.
# 


# #### 4.4.1. t-SNE
# 


# perplexity=30


from sklearn.manifold import TSNE



# Aplicar t-SNE al set de entrenamiento default: perplexity=30 max_iter=1000
tsne_per_30 = TSNE(n_components=2, random_state=0).set_output(
    transform="pandas"
)
X_train_tsne_30 = tsne_per_30.fit_transform(X_train_scaled_ccf)
X_test_tsne_30 = tsne_per_30.transform(X_test_scaled_ccf)
# 15min - 10600k


X_train_tsne_30


# perplexity=50
# 


# Aplicar t-SNE al set de entrenamiento
tsne_per_50 = TSNE(n_components=2, random_state=0, perplexity=50).set_output(
    transform="pandas"
)
X_train_tsne_50 = tsne_per_50.fit_transform(X_train_scaled_ccf)
X_test_tsne_50 = tsne_per_50.transform(X_test_scaled_ccf)


X_train_tsne_50


# perplexity=100
# 


# Aplicar t-SNE al set de entrenamiento valores: perplexity=100
tsne_per_100 = TSNE(n_components=2, random_state=0, perplexity=100).set_output(
    transform="pandas"
)
X_train_tsne_100 = tsne_per_100.fit_transform(X_train_scaled_ccf)
X_test_tsne_100 = tsne_per_100.transform(X_test_scaled_ccf)


# #### 4.4.2. UMAP
# 


# Aplicamos UMAP


# %pip install umap


import umap.umap_ as umap

umap_ccf = umap.UMAP(n_components=2, random_state=0).set_output(
    transform="pandas"
)
X_train_umap_ccf = umap_ccf.fit_transform(X_train_scaled_ccf)
X_test_umap_ccf = umap_ccf.transform(X_test_scaled_ccf)


# ### 4.5. Reporta en tu notebook:
# 


# #### 4.5.1. **Número de componentes** retenidos.
# 


# 2


# #### 4.5.2. **Porcentaje de varianza explicada** (o criterio equivalente).
# 


tsne_per_30.explained_variance





# #### 4.5.3. Una **visualización 2-D** o 3-D (scatter) coloreada con la etiqueta disponible, si existe.
# 


# perplexity = 30


import seaborn as sns
import matplotlib.pyplot as plt


# Visualización perplexity = 30
plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=X_train_tsne_30[:, 0],
    y=X_train_tsne_30[:, 1],
    hue=y_train,
    palette="coolwarm",
    alpha=0.6,
)
plt.title("t-SNE sobre entrenamiento")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.legend(title="Fraude")
plt.show()


# perplexity = 50


# Visualización perplexity = 50
plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=X_train_tsne_30[:, 0],
    y=X_train_tsne_30[:, 1],
    hue=y_train,
    palette="coolwarm",
    alpha=0.6,
)
plt.title("t-SNE sobre entrenamiento")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.legend(title="Fraude")
plt.show()


# perplexity = 100


# Visualización  perplexity = 100
plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=X_train_tsne_30[:, 0],
    y=X_train_tsne_30[:, 1],
    hue=y_train,
    palette="coolwarm",
    alpha=0.6,
)
plt.title("t-SNE sobre entrenamiento")
plt.xlabel("t-SNE 1")
plt.ylabel("t-SNE 2")
plt.legend(title="Fraude")
plt.show()


# UMAP


# Visualización
plt.figure(figsize=(8, 6))
sns.scatterplot(
    x=X_train_umap_ccf[:, 0],
    y=X_train_umap_ccf[:, 1],
    hue=y_train,
    palette="coolwarm",
    alpha=0.6,
)
plt.title("UMAP sobre entrenamiento")
plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.legend(title="Fraude")
plt.show()


# #### 4.5.4. Una breve conclusión (2-3 frases) sobre si la proyección revela estructura o correlaciones.
# 


# 


# ---
# 
# ## 5. Energy Efficiency Data: Instrucciones generales.
# 


# Se realizó un análisis energético utilizando 12 formas de edificios diferentes simuladas en Ecotect. Estas edificaciones varían en el área de acristalamiento (Glazing_Area), la distribución del área de acristalamiento (Glazing_Area_Distribution) y la orientación (Orientation), entre otros parámetros.
# 
# Se simularon varias configuraciones a partir de estas características para obtener un total de 768 formas de edificios únicas.
# 
# El dataset resultante comprende 768 muestras y 8 características de entrada: Relative_Compactness, Surface_Area, Wall_Area, Roof_Area, Overall_Height, Orientation, Glazing_Area, y Glazing_Area_Distribution.
# 
# El objetivo principal es predecir dos respuestas de valor real: Heating_Load (Carga de Calefacción) y Cooling_Load (Carga de Enfriamiento). Además, el dataset puede usarse para un problema de clasificación multi-clase si las respuestas se redondean al entero más cercano.
# 


# [Referencia 1: Kaggle](https://www.kaggle.com/datasets/ujjwalchowdhury/energy-efficiency-data-set/data)
# 
# [Referencia 2: UCI](https://archive.ics.uci.edu/dataset/242/energy+efficiency)
# 


# ### 5.1. Descarga el dataset indicado desde Kaggle.
# 


import os
import kagglehub

# Download latest version
path = kagglehub.dataset_download("ujjwalchowdhury/energy-efficiency-data-set")
print("-- Archivos en el directorio --")
for file in os.listdir(path):
    print(file)


# ### 5.2. Carga los datos en un notebook (pandas) e inspecciona su forma (filas × columnas).
# 


# Carga
# 


import pandas as pd

df_ee = pd.read_csv(f"{path}/energy_efficiency_data.csv")


# Forma
# 


df_resumen_dict = pd.DataFrame(
    {"Dimensiones": [df_ee.shape]},
    index=["Conjunto de Datos de Eficiencia Energética"],
)
df_resumen_dict


# ### 5.3. Estandarizar.
# 


# Crear variables de entrada
# 


X_ee = df_ee.drop(columns=["Heating_Load", "Cooling_Load"])
y_heating_ee = df_ee["Heating_Load"]
y_cooling_ee = df_ee["Cooling_Load"]


# Separar en entrenamiento y prueba
# 


from sklearn.model_selection import train_test_split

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


# X_train_ee.shape, X_test_ee.shape, y_train_heating_ee.shape, y_test_heating_ee.shape, y_train_cooling_ee.shape, y_test_cooling_ee.shape


# Columnas numéricas y categóricas
# 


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


# Creamos y aplicamos la transformación
# 


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

prep = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), ncat_cols),
    ]
)
prep.set_output(transform="pandas")
X_train_prep_ee = prep.fit_transform(X_train_ee)
X_test_prep_ee = prep.transform(X_test_ee)


# X_train_prep_ee


# ### 5.4. Aplica la técnica de reducción solicitada.
# 


from sklearn.decomposition import PCA

pca = PCA(n_components=2).set_output(transform="pandas")
X_train_pca_ee = pca.fit_transform(X_train_prep_ee)
X_test_pca_ee = pca.transform(X_test_prep_ee)


# X_train_pca_ee


# ### 5.5. Reporte.
# 


# #### 5.5.1. Componentes detenidos.
# 


# Verificar el número de componentes retenidos y la varianza explicada
print(f"Componentes principales retenidas: {pca.n_components_}")


# #### 5.5.2. Porcentaje de varianza explicada (o criterio equivalente).
# 


print(
    f"Varianza explicada acumulada: {sum(pca.explained_variance_ratio_):.2f}"
)


# #### 5.5.3. Una visualización 2-D o 3-D (scatter) coloreada con la etiqueta disponible, si existe.
# 


from matplotlib import pyplot as plt

# Visualización de la proyección PCA
plt.figure(figsize=(10, 6))
plt.scatter(
    X_train_pca_ee.iloc[:, 0],
    X_train_pca_ee.iloc[:, 1],
    c=y_train_heating_ee,
    cmap="viridis",
    alpha=0.7,
)
plt.title("Proyección LDA (2D)")
plt.xlabel("Componente Lineal 1")
plt.ylabel("Componente Lineal 2")
plt.colorbar(label="Carga Calefación")
plt.grid()
plt.show()


# Ahora un gráfico para sin preprocesar


# #### 5.5.4. Una breve conclusión (2-3 frases) sobre si la proyección revela estructura o correlaciones.
# 


# ### 5.6. Extras.
# 


# #### 5.6.1 EDA
# 


import seaborn as sns
import matplotlib.pyplot as plt


# Relación entre las variables y los targets
# 


# Visualizar distribución de los targets
plt.figure(figsize=(12, 5))
sns.histplot(y_train_heating_ee, kde=True, color="blue", label="Heating Load")
sns.histplot(y_train_cooling_ee, kde=True, color="orange", label="Cooling Load")
plt.title("Distribución de Heating Load y Cooling Load")
plt.xlabel("Carga de Calefacción / Carga de Refrigeración")
plt.ylabel("Frecuencia")
plt.legend()
plt.show()


# Analizamos su correlación con las variables numéricas
plt.figure(figsize=(12, 6))
sns.heatmap(
    X_train_ee[num_cols].corrwith(y_train_heating_ee).to_frame(),
    annot=True,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
)
plt.title("Correlación de variables numéricas con Heating Load")
plt.show()


# Evaluamos patrones no lineales con scatter plots en heating load
plt.figure(figsize=(12, 6))
for col in num_cols:
    plt.subplot(2, 3, num_cols.index(col) + 1)
    sns.scatterplot(x=X_train_ee[col], y=y_train_heating_ee, alpha=0.6)
    plt.title(f"{col} vs Heating Load")
    plt.xlabel(col)
    plt.ylabel("Heating Load")
plt.tight_layout()
plt.show()


# Evaluamos patrones no lineales con scatter plots en cooling load
plt.figure(figsize=(12, 6))
for col in num_cols:
    plt.subplot(2, 3, num_cols.index(col) + 1)
    sns.scatterplot(x=X_train_ee[col], y=y_train_cooling_ee, alpha=0.6)
    plt.title(f"{col} vs Cooling Load")
    plt.xlabel(col)
    plt.ylabel("Cooling Load")
plt.tight_layout()
plt.show()


# Investigar si los targets están correlacionados
plt.figure(figsize=(8, 6))
sns.scatterplot(x=y_train_heating_ee, y=y_train_cooling_ee, alpha=0.6)
plt.title("Heating Load vs Cooling Load")
plt.xlabel("Heating Load")
plt.ylabel("Cooling Load")
plt.grid()
plt.show()


# Podemos concluir en base a los resultados del gráfico anterior, que a un aumento en Heating Load nos lleva a un aumento de Cooling Load.
# 


# Variables numéricas
# 


# Verificamos correlaciones entre las columnas numéricas
plt.figure(figsize=(12, 6))
sns.heatmap(
    X_train_ee[num_cols].corr(),
    annot=True,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
)
plt.title("Correlación entre variables numéricas")
plt.show()


# Exploramos la distribución de las columnas numéricas
plt.figure(figsize=(12, 6))
for col in num_cols:
    plt.subplot(2, 3, num_cols.index(col) + 1)
    sns.histplot(X_train_ee[col], kde=True)
    plt.title(f"Distribución de {col}")
    plt.xlabel(col)
    plt.ylabel("Frecuencia")
plt.tight_layout()
plt.show()


# Exploramos posibles outliers

plt.figure(figsize=(12, 6))
for col in num_cols:
    plt.subplot(2, 3, num_cols.index(col) + 1)
    sns.boxplot(x=X_train_ee[col])
    plt.title(f"Boxplot de {col}")
    plt.xlabel(col)
plt.tight_layout()
plt.show()


# Analizamos combinaciones que puedan estar restringidas en las columnas numéricas de manera no gráfica
from scipy.stats import pearsonr


def analizar_combinaciones_restringidas(df, cols):
    combinaciones = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            col1 = cols[i]
            col2 = cols[j]
            corr, _ = pearsonr(df[col1], df[col2])
            if abs(corr) > 0.8:  # Umbral de alta correlación
                combinaciones.append((col1, col2, corr))
    return combinaciones


combinaciones_restringidas = analizar_combinaciones_restringidas(
    X_train_ee, num_cols
)

# Verificamos si hay combinaciones de columnas que puedan estar restringidas
if len(combinaciones_restringidas) == 0:
    print("No se encontraron combinaciones de columnas con alta correlación.")
# Verificamos si hay combinaciones de columnas que puedan estar restringidas
else:
    print("Se encontraron combinaciones de columnas con alta correlación.")
    for col1, col2, corr in combinaciones_restringidas:
        print(f"'{col1}' y '{col2}': Correlación = '{corr:.2f}'")


# Relaciones visuales
# 


# Unimos las variables numéricas y los targets en un solo DataFrame
df_pairplot = X_train_ee[num_cols].copy()
df_pairplot["Heating_Load"] = y_train_heating_ee.values
df_pairplot["Cooling_Load"] = y_train_cooling_ee.values

sns.pairplot(
    df_pairplot,
    diag_kind="kde",
    hue="Heating_Load",
    palette="coolwarm",
)
plt.suptitle("Pairplot de variables numéricas y Heating/Cooling Load", y=1.02)
plt.show()


# ---
# # <center>Parte 2</center>
# ---
# 


# ## 1. Fashion MNIST: Instrucciones generales.
# 
# Para cada uno de los datasets usados en la Parte 1:
# 
# ### 1.1. **Prepara los datos**:
# 
# #### 1.1.1 Usa la versión reducida del dataset (por PCA, ICA, LDA, etc.).
# 


# X_train_minmax
# X_test_minmax

# X_train_fm_pca
# X_test_fm_pca


# ### 1.2. **Divide el dataset** en conjuntos de entrenamiento y prueba (ej. 80/20).
# 


len_X_train = len(X_train_fm)
len_X_test = len(X_test_fm)
len_y_train = len(y_train_fm)
len_y_test = len(y_test_fm)
porcentaje_X_train = len_X_train / (len_X_train + len_X_test) * 100
porcentaje_X_test = len_X_test / (len_X_train + len_X_test) * 100
porcentaje_y_test = len_y_test / (len_y_train + len_y_test) * 100
porcentaje_y_train = len_y_train / (len_y_train + len_y_test) * 100
print(
    f"Cantidad de datos de entrenamiento (X): {len_X_train} ({porcentaje_X_train:.2f}%)"
)
print(f"Cantidad de datos de test (X): {len_X_test} ({porcentaje_X_test:.2f}%)")
print(
    f"Cantidad de datos de entrenamiento (y): {len_y_train} ({porcentaje_y_train:.2f}%)"
)
print(f"Cantidad de datos de test (y): {len_y_test} ({porcentaje_y_test:.2f}%)")


# ### 1.3. **Entrena al menos dos modelos supervisados**:
# 
# `LogisticRegression`, `KNeighborsClassifier`, `SVC`.
# 


from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

# Logistic Regression
# Crear pipeline que solo contiene el modelo
pipeline_logreg = Pipeline([("clf", LogisticRegression(max_iter=1000))])

# Entrenar
pipeline_logreg.fit(X_train_fm_pca, y_train_fm)

# SVM
pipeline_svm = Pipeline([("clf", SVC(kernel="rbf"))])
pipeline_svm.fit(X_train_fm_pca, y_train_fm)

# k-NN
pipeline_knn = Pipeline([("clf", KNeighborsClassifier(n_neighbors=5))])
pipeline_knn.fit(X_train_fm_pca, y_train_fm)


# Predict logreg, svm y knn
y_pred_lr = pipeline_logreg.predict(X_test_fm_pca)
y_pred_svm = pipeline_svm.predict(X_test_fm_pca)
y_pred_knn = pipeline_knn.predict(X_test_fm_pca)


# ### 1.4. **Evalúa el rendimiento**:
# 
# `accuracy`, `precision`, `recall`, `F1-score`, `confusion_matrix`, `ROC-AUC`.
# 


import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

# Crear un DataFrame para almacenar los resultados
results = []

for model_name, y_pred in zip(
    ["Logistic Regression", "SVM", "k-NN"], [y_pred_lr, y_pred_svm, y_pred_knn]
):
    report = classification_report(y_test, y_pred, output_dict=True)
    for label, metrics in report.items():
        if label not in ["accuracy", "macro avg", "weighted avg"]:
            results.append(
                {
                    "Modelo": model_name,
                    "Clase": label,
                    "Precision": metrics["precision"],
                    "Recall": metrics["recall"],
                    "F1-score": metrics["f1-score"],
                    "Soporte": metrics["support"],
                }
            )

df_results = pd.DataFrame(results)
df_results


# ### 1.5. **Compara resultados**:
# 
# #### 1.5.1 Entrena los mismos modelos usando las **features originales** (sin reducción).
# 
# #### 1.5.2 Compara el rendimiento con y sin reducción de dimensionalidad.
# 
# #### 1.5.3 Usa una tabla o resumen visual.
# 
# ---
# 


# ## 2. Human activity recognition smartphones dataset:: Instrucciones generales.
# 
# Para cada uno de los datasets usados en la Parte 1:
# 
# ### 2.1. **Prepara los datos**:
# 
# #### 2.1.1 Usa la versión reducida del dataset (por PCA, ICA, LDA, etc.).
# 
# #### 2.1.2 Si es necesario, vuelve a calcular la reducción con `scikit-learn`.
# 
# ### 2.2. **Divide el dataset** en conjuntos de entrenamiento y prueba (ej. 80/20).
# 
# ### 2.3. **Entrena al menos dos modelos supervisados**:
# 
# #### 2.3.1 Para clasificación: `LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `RandomForestClassifier`, etc.
# 
# #### 2.3.2 Para regresión: `LinearRegression`, `Ridge`, `RandomForestRegressor`, etc.
# 
# ### 2.4. **Evalúa el rendimiento**:
# 
# #### 2.4.1 Clasificación: `accuracy`, `precision`, `recall`, `F1-score`, `confusion_matrix`, `ROC-AUC`.
# 
# #### 2.4.2 Regresión: `MAE`, `RMSE`, `R²`.
# 
# ### 2.5. **Compara resultados**:
# 
# #### 2.5.1 Entrena los mismos modelos usando las **features originales** (sin reducción).
# 
# #### 2.5.2 Compara el rendimiento con y sin reducción de dimensionalidad.
# 
# #### 2.5.3 Usa una tabla o resumen visual.
# 
# ---
# 


# ## 3. Wine quality: Instrucciones generales.
# 
# Para cada uno de los datasets usados en la Parte 1:
# 
# ### 3.1. **Prepara los datos**:
# 
# #### 3.1.1 Usa la versión reducida del dataset (por PCA, ICA, LDA, etc.).
# 
# #### 3.1.2 Si es necesario, vuelve a calcular la reducción con `scikit-learn`.
# 
# ### 3.2. **Divide el dataset** en conjuntos de entrenamiento y prueba (ej. 80/20).
# 
# ### 3.3. **Entrena al menos dos modelos supervisados**:
# 
# #### 3.3.1 Para clasificación: `LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `RandomForestClassifier`, etc.
# 
# #### 3.3.2 Para regresión: `LinearRegression`, `Ridge`, `RandomForestRegressor`, etc.
# 
# ### 3.4. **Evalúa el rendimiento**:
# 
# #### 3.4.1 Clasificación: `accuracy`, `precision`, `recall`, `F1-score`, `confusion_matrix`, `ROC-AUC`.
# 
# #### 3.4.2 Regresión: `MAE`, `RMSE`, `R²`.
# 
# ### 3.5. **Compara resultados**:
# 
# #### 3.5.1 Entrena los mismos modelos usando las **features originales** (sin reducción).
# 
# #### 3.5.2 Compara el rendimiento con y sin reducción de dimensionalidad.
# 
# #### 3.5.3 Usa una tabla o resumen visual.
# 
# ---
# 


# ## 4. Credit card fraud: Instrucciones generales.
# 
# Para cada uno de los datasets usados en la Parte 1:
# 
# ### 4.1. **Prepara los datos**:
# 
# #### 4.1.1 Usa la versión reducida del dataset (por PCA, ICA, LDA, etc.).
# 
# #### 4.1.2 Si es necesario, vuelve a calcular la reducción con `scikit-learn`.
# 
# ### 4.2. **Divide el dataset** en conjuntos de entrenamiento y prueba (ej. 80/20).
# 
# ### 4.3. **Entrena al menos dos modelos supervisados**:
# 
# #### 4.3.1 Para clasificación: `LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `RandomForestClassifier`, etc.
# 
# #### 4.3.2 Para regresión: `LinearRegression`, `Ridge`, `RandomForestRegressor`, etc.
# 
# ### 4.4. **Evalúa el rendimiento**:
# 
# #### 4.4.1 Clasificación: `accuracy`, `precision`, `recall`, `F1-score`, `confusion_matrix`, `ROC-AUC`.
# 
# #### 4.4.2 Regresión: `MAE`, `RMSE`, `R²`.
# 
# ### 4.5. **Compara resultados**:
# 
# #### 4.5.1 Entrena los mismos modelos usando las **features originales** (sin reducción).
# 
# #### 4.5.2 Compara el rendimiento con y sin reducción de dimensionalidad.
# 
# #### 4.5.3 Usa una tabla o resumen visual.
# 
# ---
# 


# ## 5. Energy Efficiency Data: Instrucciones generales.
# 


# ### 5.1. **Prepara los datos**:
# 


# #### 5.1.1 Usa la versión reducida del dataset (por PCA, ICA, LDA, etc.).
# 


# X_train_prep_ee
# X_test_prep_ee


# X_train_pca_ee
# X_test_pca_ee


# ### 5.2. **Divide el dataset** en conjuntos de entrenamiento y prueba (ej. 80/20).
# 


porcentaje_X_train = len(X_train_ee) / (len(X_train_ee) + len(X_test_ee)) * 100
porcentaje_X_test = len(X_test_ee) / (len(X_train_ee) + len(X_test_ee)) * 100
porcentaje_y_test = (
    len(y_test_heating_ee)
    / (len(y_train_heating_ee) + len(y_test_heating_ee))
    * 100
)
porcentaje_y_train = (
    len(y_train_heating_ee)
    / (len(y_train_heating_ee) + len(y_test_heating_ee))
    * 100
)
print(
    f"Cantidad de datos de entrenamiento (X): {len(X_train_ee)} ({porcentaje_X_train:.2f}%)"
)
print(
    f"Cantidad de datos de test (X): {len(X_test_ee)} ({porcentaje_X_test:.2f}%)"
)
print(
    f"Cantidad de datos de entrenamiento (y): {len(y_train_heating_ee)} ({porcentaje_y_train:.2f}%)"
)
print(
    f"Cantidad de datos de test (y): {len(y_test_heating_ee)} ({porcentaje_y_test:.2f}%)"
)


# ### 5.3. **Entrena al menos dos modelos supervisados**:
# 
# `LinearRegression`, `Ridge`, `RandomForestRegressor`
# 


from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge

models = {
    "Random Forest": RandomForestRegressor(random_state=0),
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(),
}

targets_train = {
    "Heating_Load": y_train_heating_ee,
    "Cooling_Load": y_train_cooling_ee,
}
targets_test = {
    "Heating_Load": y_test_heating_ee,
    "Cooling_Load": y_test_cooling_ee,
}


results = {}
for target_name in targets_train:
    y_train = targets_train[target_name]
    y_test = targets_test[target_name]
    for model_name, model in models.items():
        model.fit(X_train_pca_ee, y_train)
        y_pred = model.predict(X_test_pca_ee)
        results[f"{model_name} - {target_name}"] = y_pred
    results[f"{target_name}_real"] = y_test.reset_index(drop=True)

y_results_ee = pd.DataFrame(results)
y_results_ee


# ### 5.4. **Evalúa el rendimiento**:
# 


# `MAE`, `RMSE`, `R²`.
# 


# Usamos results
# results.keys()


from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)

mae_results = {}
rmse_results = {}
r2_results = {}

for key in results:
    if key.endswith("_real"):
        continue  # saltar los valores reales
    # Determinar si es Heating o Cooling
    if "Heating_Load" in key:
        y_true = results["Heating_Load_real"]
    elif "Cooling_Load" in key:
        y_true = results["Cooling_Load_real"]
    else:
        continue
    y_pred = results[key]
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mae_results[key] = mae
    rmse_results[key] = rmse
    r2_results[key] = r2

y_metrics_ee = pd.DataFrame(
    {"MAE": mae_results, "RMSE": rmse_results, "R2": r2_results}
)
y_metrics_ee


# ### 5.5. **Compara resultados**:
# 


# #### 5.5.1 Entrena los mismos modelos usando las **features originales** (sin reducción).
# 


# X_train_prep_ee
# X_test_prep_ee


targets_train.keys()


rows = []
for target_name in targets_train:
    y_train = targets_train[target_name]
    y_test = targets_test[target_name]
    for model_name, model in models.items():
        # Con reducción
        model.fit(X_train_pca_ee, y_train)
        y_pred_pca = model.predict(X_test_pca_ee)
        rows.append(
            {
                "Target": target_name,
                "Modelo": model_name,
                "Tipo": "PCA",
                "MAE": mean_absolute_error(y_test, y_pred_pca),
                "RMSE": root_mean_squared_error(y_test, y_pred_pca),
                "R2": r2_score(y_test, y_pred_pca),
            }
        )
        # Sin PCA pero con preprocesamiento (StandardScaler + OneHotEncoder)
        model.fit(X_train_prep_ee, y_train)
        y_pred_prep = model.predict(X_test_prep_ee)
        rows.append(
            {
                "Target": target_name,
                "Modelo": model_name,
                "Tipo": "Con Preprocesamiento",
                "MAE": mean_absolute_error(y_test, y_pred_prep),
                "RMSE": root_mean_squared_error(y_test, y_pred_prep),
                "R2": r2_score(y_test, y_pred_prep),
            }
        )
        # Sin PCA ni preprocesamiento
        model.fit(X_train_ee, y_train)
        y_pred_no_prep = model.predict(X_test_ee)
        rows.append(
            {
                "Target": target_name,
                "Modelo": model_name,
                "Tipo": "Sin Preprocesamiento",
                "MAE": mean_absolute_error(y_test, y_pred_no_prep),
                "RMSE": root_mean_squared_error(y_test, y_pred_no_prep),
                "R2": r2_score(y_test, y_pred_no_prep),
            }
        )

df_metrics_total = pd.DataFrame(rows)


# #### 5.5.2 Compara el rendimiento con y sin reducción de dimensionalidad.
# 


# Usamos df_metrics_total para calcular desempeño de los modelos
df_metrics_total.sort_values(by=["Target", "Modelo", "Tipo"], inplace=True)
df_metrics_total.reset_index(drop=True, inplace=True)
df_g = (
    df_metrics_total.groupby(["Target", "Modelo", "Tipo"])["MAE"]
    .max()
    .reset_index()
)
df_g


df_metrics_total.sort_values(by="MAE", ascending=False)[
    ["MAE", "Target", "Modelo", "Tipo"]
]


df_metrics_total.sort_values(by="RMSE", ascending=False)[
    ["RMSE", "Target", "Modelo", "Tipo"]
]


df_metrics_total.sort_values(by="R2", ascending=False)[
    ["R2", "Target", "Modelo", "Tipo"]
]


# #### 5.5.3 Usa una tabla o resumen visual.
# 


# Resumen de resultados
df_metrics_total.groupby(["Target", "Modelo", "Tipo"]).agg(
    {"MAE": "mean", "RMSE": "mean", "R2": "mean"}
).reset_index().sort_values(by=["Target", "Modelo", "Tipo"])


# ---
# 


# ---
# ---
# 


from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.decomposition import PCA

estimators = [("reduce_dim", PCA()), ("clf", SVC())]
pipe = Pipeline(estimators)
pipe


pipe[:1]


from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectKBest

iris = load_iris()
pipe = Pipeline(
    steps=[("select", SelectKBest(k=2)), ("clf", LogisticRegression())]
)
pipe


pipe.fit(iris.data, iris.target)
pipe[:-1].get_feature_names_out(iris.feature_names)


pipe = Pipeline(steps=[("reduce_dim", PCA()), ("clf", SVC())])
pipe.set_params(clf__C=10)


