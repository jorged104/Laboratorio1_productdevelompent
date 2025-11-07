# Laboratorio 1 - AutoML con DVC
## Maestría en Data Science - IIO

### 📋 Descripción
Pipeline automatizado de Machine Learning con gestión de experimentación usando DVC (Data Version Control) y Git.

### 🎯 Objetivo
Construir un flujo reproducible que permita:
- Entrenar automáticamente distintos modelos y configuraciones
- Versionar resultados y métricas de cada experimento
- Comparar rendimiento entre versiones de datos y modelos

---

## 🚀 Instalación y Configuración

### Prerequisitos
- Python 3.8+
- Git
- pip o uv (package manager)

### Instalación de Dependencias

```bash
# Opción 1: Con pip
pip install pandas scikit-learn pyyaml dvc

# Opción 2: Con uv (más rápido)
pip install uv
uv pip install pandas scikit-learn pyyaml dvc
```

---

## 📦 Estructura del Proyecto

```
automl-lab/
├── data/
│   ├── dataset_v1.csv
│   ├── dataset_v2.csv
│   ├── dataset_v3.csv
│   └── processed.csv
├── src/
│   ├── preprocess.py
│   ├── train.py
│   └── evaluate.py
├── dvc.yaml
├── params.yml
├── metrics.json
└── README.md
```

---

## 🔧 Comandos de Ejecución

###  Inicialización del Proyecto

```bash
# Inicializar Git
git init
git add .
git commit -m "Initial commit"

# Inicializar DVC
dvc init
git add .dvc .dvcignore
git commit -m "Initialize DVC"
```


### Versionar Dataset con DVC

```bash
# Agregar dataset a DVC
dvc add data/dataset_v1.csv

# Commit del archivo .dvc
git add data/dataset_v1.csv.dvc data/.gitignore
git commit -m "Add dataset v1"

```

###  Ejecutar Pipeline Completo

```bash
dvc repro

```

### 5️⃣ Ver Métricas

```bash
# Ver métricas actuales
dvc metrics show

# Ver métricas en formato JSON
cat metrics.json
```

### 6️⃣ Crear Tag de Versión

```bash
git add .
git commit -m "v1: Pipeline completo con dataset inicial"
git tag -a v1 -m "Version 1: Dataset inicial, 3 modelos"
```

---

## 📊 Evolución de Datasets

### Versión 2: Limpieza de Datos

```bash
dvc add data/dataset_v2.csv
git add data/dataset_v2.csv.dvc
git commit -m "Dataset v2: datos limpios"

# Actualizar params.yml
# dataset_path: data/dataset_v2.csv

dvc repro

dvc metrics diff v1
```

### Versión 3: Dataset Ampliado

```bash
dvc add data/dataset_v3.csv
git add data/dataset_v3.csv.dvc
git commit -m "Dataset v3: dataset ampliado"
dvc repro
dvc metrics diff v1 v2
```

### Versión 4: Transformaciones

```bash
dvc add data/dataset_v4.csv
git add data/dataset_v4.csv.dvc
git commit -m "Dataset v4: features transformadas"

dvc repro
git add metrics.json
git commit -m "v4: Resultados con dataset transformado"
git tag -a v4 -m "Version 4: Dataset con transformaciones"
```

---

## 📈 Comparación de Versiones

```bash
# Comparar métricas entre dos versiones
dvc metrics diff v1 v4 --targets metrics.json
```

---

## 🔄 Reproducir Experimentos Pasados

```bash
# Volver a una versión anterior
git checkout v1
dvc checkout

# Reproducir ese experimento
dvc repro

# Volver a la versión actual
git checkout main
dvc checkout
```

