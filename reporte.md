# REPORTE DE ANÁLISIS - Evolución del Pipeline AutoML
**Laboratorio 1 - Gestión de Experimentación con DVC**

Maestría en Data Science - Universidad Galileo  
Noviembre 2025

---

## RESUMEN EJECUTIVO

Este reporte analiza la evolución de tres modelos de regresión (Linear, Random Forest, Gradient Boosting) a través de cuatro versiones del dataset California Housing. El mejor resultado final se obtuvo con **Gradient Boosting en v4** (R² = 0.7925), logrando una mejora de **0.00275** sobre la versión inicial.

---

## 1. EVOLUCIÓN POR VERSIÓN

### v1 → v2: Dataset Limpiado
**Cambios aplicados:** Eliminación de duplicados y valores nulos  
**Tamaño:** 16,512 → 16,738 observaciones train (+226)

| Modelo | R² v1 | R² v2 | Cambio | Tendencia |
|--------|-------|-------|--------|-----------|
| Gradient Boosting | 0.7897 | 0.7618 | -0.0280 | Empeoró |
| Random Forest | 0.7410 | 0.7144 | -0.0265 |Empeoró |
| Linear | 0.5758 | 0.5444 | -0.0314 |  Empeoró |

**Análisis:**  
La limpieza de datos paradójicamente redujo el rendimiento en todos los modelos. Esto sugiere que:
- Los duplicados removidos contenían patrones importantes
- La imputación de nulos introdujo ruido
- El dataset original ya estaba relativamente limpio

**Mejor modelo:** Gradient Boosting (R² = 0.7618)

---

### v2 → v3: Dataset Ampliado
**Cambios aplicados:** Duplicación del dataset con augmentation  
**Tamaño:** 16,738 → 33,024 observaciones train (+16,286)

| Modelo | R² v2 | R² v3 | Cambio | Tendencia |
|--------|-------|-------|--------|-----------|
| Linear | 0.5444 | 0.5794 | +0.0351 |  Mejoró |
| Gradient Boosting | 0.7618 | 0.7083 | -0.0534 |  Empeoró |
| Random Forest | 0.7144 | 0.6659 | -0.0486 |  Empeoró |

**Análisis:**  
Resultado mixto - el modelo lineal mejoró mientras los modelos complejos empeoraron:
- Linear Regression se benefició del mayor volumen de datos
- Random Forest y Gradient Boosting sufrieron por el ruido del augmentation
- El augmentation probablemente introdujo patrones artificiales que confundieron modelos complejos

**Mejor modelo:** Gradient Boosting (R² = 0.7083)

---

### v3 → v4: Feature Engineering
**Cambios aplicados:** 
- Nuevas features derivadas (RoomsPerHousehold, BedroomsPerRoom, PopulationPerHousehold)
- Transformaciones logarítmicas (LogPopulation, LogMedInc)
- Features: 8 → 11 (+3)

**Tamaño:** 33,024 → 16,512 observaciones train (volvió al tamaño original)

| Modelo | R² v3 | R² v4 | Cambio | Tendencia |
|--------|-------|-------|--------|-----------|
| Gradient Boosting | 0.7083 | 0.7925 | +0.0842 | Mejoró significativamente |
| Random Forest | 0.6659 | 0.7412 | +0.0753 | Mejoró significativamente |
| Linear | 0.5794 | 0.6331 | +0.0537 |  Mejoró |

**Análisis:**  
Mejora dramática en todos los modelos:
- Feature engineering fue la estrategia más efectiva
- Features derivadas capturaron relaciones no lineales importantes
- Transformaciones logarítmicas normalizaron distribuciones sesgadas
- Reducción de tamaño eliminó el ruido del augmentation

**Mejor modelo:** Gradient Boosting (R² = 0.7925)

---

## 2. COMPARACIÓN v1 → v4 (RESULTADO FINAL)

### Métricas Finales

| Modelo | MAE v1 | MAE v4 | RMSE v1 | RMSE v4 | R² v1 | R² v4 | Mejora R² |
|--------|--------|--------|---------|---------|-------|-------|-----------|
| **Gradient Boosting** | 0.359 | 0.354 | 0.525 | 0.521 | **0.790** | **0.792** | **+0.003** |
| Random Forest | 0.400 | 0.400 | 0.583 | 0.582 | 0.741 | 0.741 | +0.000 |
| Linear | 0.533 | 0.512 | 0.746 | 0.693 | 0.576 | 0.633 | +0.057 |

### Hallazgos Clave

**1. Gradient Boosting - Ganador Final**
- Mejor rendimiento en v1 y v4
- Mejora marginal pero consistente (+0.3%)
- MAE: 0.354 (mejor predicción promedio)
- RMSE: 0.521 (manejo robusto de outliers)

**2. Random Forest - Estable**
- Rendimiento prácticamente idéntico entre v1 y v4
- El feature engineering no lo benefició significativamente
- Ya capturaba bien las relaciones no lineales

**3. Linear Regression - Mayor Mejora Relativa**
- Mejora de +9.9% en R² (0.576 → 0.633)
- Se benefició enormemente del feature engineering
- Las transformaciones logarítmicas y features derivadas linearizaron relaciones

**4. Impacto de Features**
- v1: 8 features originales
- v4: 11 features (3 nuevas derivadas)
- **+37.5% más features = mejor modelado de relaciones**

---

## 3. ANÁLISIS DE ERRORES

### MAE (Mean Absolute Error) - Interpretación Práctica

| Modelo | MAE v4 | Interpretación |
|--------|--------|----------------|
| Gradient Boosting | 0.354 | Error promedio de $354,000 en predicción |
| Random Forest | 0.400 | Error promedio de $400,000 en predicción |
| Linear | 0.512 | Error promedio de $512,000 en predicción |

**Nota:** Target = MedHouseVal en unidades de $100,000

### RMSE vs MAE

Todos los modelos tienen RMSE > MAE, indicando:
- Presencia de outliers en las predicciones
- Algunos errores grandes penalizan más el RMSE
- Gradient Boosting maneja mejor los casos extremos



## 5. MODELO RECOMENDADO

### **Gradient Boosting v4**

**Justificación:**
- **Mejor R²:** 0.7925 (explica 79.25% de la varianza)
- **Menor MAE:** $354,000 error promedio
- **Menor RMSE:** 0.521 (robusto a outliers)
- **Consistente:** Mejor rendimiento en 3 de 4 versiones

**Hiperparámetros Finales:**
```yaml
n_estimators: 150
learning_rate: 0.1
max_depth: 3
```

**Capacidad Predictiva:**
- Predicción precisa dentro de ~$354k en promedio
- 79.25% de la variabilidad de precios explicada
- Robusto ante outliers y casos extremos

---


## 7. CONCLUSIONES

1. **Feature engineering es la estrategia más efectiva** para mejorar modelos de regresión en este dataset

2. **Gradient Boosting es el mejor modelo** para predecir precios de vivienda con estas características

3. **La limpieza de datos y augmentation no siempre mejoran resultados** - se debe validar su impacto

4. **Linear Regression mostró la mayor mejora relativa** (+9.9%), demostrando que features bien diseñadas pueden hacer competitivos modelos simples

5. **DVC + Git proporcionan control total** sobre la evolución de datos y experimentos
