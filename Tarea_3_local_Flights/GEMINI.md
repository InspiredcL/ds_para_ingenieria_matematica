# Mandatos Técnicos - Tarea 3: Predicción de Vuelos

## 1. Instante de Predicción (Punto Crítico)
- Todas las características ($X$) deben ser conocidas en $t \le t_{pushback}$.
- Prohibida la fuga de datos (*Data Leakage*) con variables post-pushback.

## 2. Integridad Estadística
- **Validación**: `TimeSeriesSplit` (k=3) para respetar la causalidad temporal.
- **División**: Entrenamiento (Junio-Julio), Prueba (Agosto).

## 3. Optimización de Memoria
- Uso de `dtypes` optimizados (categoricals, float32/float64).
- Liberación explícita mediante `gc.collect()`.

## 4. Criterios de Evaluación
- **Umbral**: $P(Y=1|X) \ge 0.70$ calibrado mediante Regresión Isotónica.
- **Métrica Primaria**: F1-Score sobre umbral.
