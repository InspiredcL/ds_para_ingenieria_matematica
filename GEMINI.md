# Mandatos Técnicos y Arquitectura - Predicción de Vuelos

Este documento establece las reglas fundamentales de arquitectura y modelado para el proyecto de predicción de retrasos de vuelos.

## 1. Instante de Predicción y Selección de Características
- **Regla de Oro:** Todas las características predictivas ($X$) deben ser conocidas en el instante $t \le t_{pushback}$ (momento en que el avión se separa de la puerta de embarque).
- **Restricción de Fuga de Datos (Data Leakage):** Está estrictamente prohibido utilizar variables que se generen posterior al pushback como *features* del modelo. 
    - *Ejemplos Prohibidos:* `TaxiOut`, `WheelsOff`, `WheelsOn`, `TaxiIn`, `ArrTime`, y cualquier columna de "Causa de Retraso" (`WeatherDelay`, etc.).
    - Estas variables solo pueden usarse para la construcción de la etiqueta objetivo ($Y$) o en el Análisis Exploratorio de Datos (EDA).

## 2. Integridad Estadística y Causalidad Temporal
- **División de Datos (Splitting):** Se debe emplear una división cronológica (*Out-of-Time*). No utilizar particiones aleatorias que mezclen pasado y futuro.
    - *Configuración Actual:* Entrenamiento (Junio-Julio), Prueba (Agosto).
- **Validación Cruzada:** Para modelos de series temporales o datos con dependencia temporal, utilizar `TimeSeriesSplit`.

## 3. Gestión de Recursos Computacionales
- Dada la magnitud de los datasets de la BTS, se debe priorizar la eficiencia en memoria:
    - Uso de tipos de datos (`dtypes`) optimizados al cargar CSVs.
    - Liberación explícita de memoria (`del df; gc.collect()`) tras transformaciones pesadas.
    - Procesamiento modular mediante scripts (`descarga_flights.py`, `descarga_airports.py`) para mantener los notebooks livianos.

## 4. Criterios de Evaluación Operacional
- **Umbral de Clasificación:** Se aplica un umbral estricto de $P(Y=1|X) \ge 0.70$ para clasificar un vuelo como "A tiempo".
- **Métrica Primaria:** F1-Score ponderado por el umbral, priorizando la precisión operativa para minimizar falsos positivos en la predicción de puntualidad.


---

# Estándar y Arquitectura de Notebooks Jupyter (.ipynb)

Este estándar es de cumplimiento obligatorio para todos los cuadernos del repositorio.

## 1. Estructura Pedagógica de Celdas (Formato Tutorial)
1. **Contexto Previo:** Toda celda de código debe ir precedida por una celda Markdown que explique su fundamento conceptual y objetivos.
2. **Código Modular:** Código limpio, eficiente y reproducible.
3. **Interpretación Inmediata de Celdas Ejecutadas:**
   - **Regla Estricta:** Inmediatamente después de **cada celda ejecutada que arroje una salida** (`outputs`), debe incluirse una celda Markdown con la interpretación del resultado:
     ```markdown
     > 💡 **Interpretación del resultado:** [Análisis cuantitativo de la salida]
     ```
     o para visualizaciones:
     ```markdown
     > 💡 **Interpretación del gráfico:** [Descripción empírica de patrones, dispersión, tendencias o agrupamientos basada en números]
     ```

## 2. Comentarios Basados en Números (Rigor Cuantitativo)
- Queda prohibido el uso de comentarios genéricos o vagos. Toda interpretación debe citar los valores numéricos exactos arrojados:
  - Dimensiones de matrices y DataFrames (`(filas, columnas)`).
  - Tasas de valores faltantes y proporciones de balance de clases (ej. $99.83\%$ vs $0.17\%$).
  - Métricas de evaluación con precisión numérica relevante ($\text{Accuracy}$, $\text{Recall}$, $\text{F1-Score}$, $\text{ROC-AUC}$, $R^2$, $\text{MAE}$, $\text{RMSE}$).
  - Valores cuantitativos de ejes, modas, rangos intercuartílicos (IQR) y correlaciones ($r$).

## 3. Formalización Matemática de Métricas
- Las métricas empleadas deben incluir una celda previa con su definición teórica y formulación matemática en LaTeX ($\text{MAE}$, $\text{RMSE}$, $R^2$, $\text{Precision}$, $\text{Recall}$, $\text{F1}$, $\text{ROC-AUC}$, Silhouette, etc.).

## 4. Política de Ejecución Eficiente
- Si el notebook ya cuenta con salidas de ejecución almacenadas, se leen e interpretan directamente.
- Si faltan salidas, se ejecuta el notebook a menos que el tiempo de cómputo sea prohibitivo (datasets masivos > 1GB o GridSearch extensos), en cuyo caso se emplean los resultados ya consolidados.

## 5. Cierre Obligatorio con Síntesis Ejecutiva
- Todo cuaderno debe finalizar con una sección:
  ```markdown
  ## 📌 Conclusiones y Hallazgos Clave
  ```
  que sintetice cuantitativamente los resultados clave, comparativas de modelos y conclusiones operacionales.
