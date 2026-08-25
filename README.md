# 🛡️ Clasificación Automática de Reportes de Violencia de Género (Women Help-MX)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E.svg?logo=huggingface)](https://huggingface.co/)
[![BETO](https://img.shields.io/badge/Model-BETO%20(BERT%20Spanish)-orange.svg)](https://huggingface.co/dccuchile/bert-base-spanish-wwm-cased)
[![Paper](https://img.shields.io/badge/IEEE-Report%20PDF-red.svg)](Informe_IEEE/Informe%20Final%20PLN.pdf)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Proyecto de Procesamiento de Lenguaje Natural (PLN) para la **detección y categorización automática de reportes narrativos de violencia de género** basados en el corpus de **Women Help-MX** (norte de México), desarrollado en el marco académico de la **Universidad Nacional de San Antonio Abad del Cusco (UNSAAC)**.

---

## 📌 Tabla de Contenidos
1. [Descripción del Problema](#-descripción-del-problema)
2. [Subtareas Abordadas](#-subtareas-abordadas)
3. [Arquitectura del Pipeline](#-arquitectura-del-pipeline)
4. [Estrategia de Modelado](#-estrategia-de-modelado)
5. [Resultados y Comparativa](#-resultados-y-comparativa)
6. [Análisis de Errores y Falsos Negativos Críticos](#-análisis-de-errores-y-falsos-negativos-críticos)
7. [Consideraciones Éticas](#-consideraciones-éticas)
8. [Estructura del Repositorio](#-estructura-del-repositorio)
9. [Cómo Ejecutar](#-cómo-ejecutar)
10. [Autor](#-autor)

---

## 📖 Descripción del Problema

Los centros de atención a víctimas reciben miles de denuncias y testimonios en texto libre redactados por personal institucional y trabajadoras sociales. Estos textos presentan particularidades complejas:
* **Léxico y jerga institucional del norte de México:** Abreviaturas recurrentes (*US* = Usuaria, *AGRE* = Agresor, *PSIC* = Psicología, *MPC* = Ministerio Público).
* **Corrupción de caracteres:** Codificación *latin-1* embebida en textos UTF-8 (`AÃ‘OS` $\rightarrow$ `AÑOS`).
* **Severo desbalance de clases:** La violencia extrema (*Severe*) representa menos del **4.5%** del total de casos.

---

## 🎯 Subtareas Abordadas

### 🔹 Subtarea 1 (ST1): Grado de Severidad (Multi-clase)
Clasificación en 4 categorías mutuamente excluyentes:
* `Mild` (Leve)
* `Medium` (Moderado)
* `High` (Alto)
* `Severe` (Severo / Riesgo inminente)

### 🔹 Subtarea 2 (ST2): Tipos de Violencia (Multi-etiqueta)
Identificación simultánea de 7 tipos de violencia no excluyentes:
* `Economic` (Económica)
* `Physical` (Física)
* `Property` (Patrimonial / Propiedad)
* `Psychological` (Psicológica)
* `Sexual` (Sexual)
* `Vicarious` (Vicaria — a través de hijos o seres queridos)
* `N/A` (No aplica / Trámite administrativo)

---

## 🏗️ Arquitectura del Pipeline

```mermaid
graph TD
    A[Narrativa en Texto Libre] --> B[Preprocesamiento & Limpieza]
    B --> B1[ftfy: Corrección de codificación]
    B --> B2[Expansión de jerga regional: AGRE, US, MPC]
    B --> B3[Normalización Unicode NFC & regex]
    
    B --> C{Flujo de Modelado}
    
    C -->|Nivel 1: Baseline| D[TF-IDF N-Gramas Palabras + Chars]
    D --> D1[LogReg / LinearSVC / RandomForest]
    
    C -->|Nivel 2: Intermedio| E[Embeddings BETO Frozen]
    E --> E1[CLS + Mean Pooling: 1536 dims]
    E1 --> E2[LogReg / SVM]
    
    C -->|Nivel 3: Avanzado| F[Fine-Tuning BETO End-to-End]
    F --> F1[ST1: Focal Loss gamma=2.0 + Class Weights]
    F --> F2[ST2: BCEWithLogitsLoss + Umbrales Optimizados]
```

---

## ⚙️ Estrategia de Modelado

1. **Baseline Tradicional (TF-IDF):**
   * N-gramas de palabras (1--2, 80k features) + N-gramas de caracteres (3--5, 50k features).
   * Búsqueda de hiperparámetros con `RandomizedSearchCV` sobre muestra estratificada del 20%.
   * Validación cruzada $k=5$ (`StratifiedKFold` para ST1 e `IterativeStratification` para ST2).

2. **Embeddings Estáticos BETO (Nivel 2):**
   * Extracción de vectores densos sin gradientes del modelo preentrenado `dccuchile/bert-base-spanish-wwm-cased`.
   * Concatenación de token `[CLS]` (768d) y `Mean Pooling` (768d) $\rightarrow$ **1536 dimensiones**.

3. **Fine-Tuning Transformer BETO (Nivel 3):**
   * Ajuste end-to-end con precisión mixta `fp16` en GPU Tesla T4.
   * **ST1:** Función de pérdida **Focal Loss** ($\gamma=2.0$) combinada con pesos balanceados por clase.
   * **ST2:** `BCEWithLogitsLoss` con pesos positivos (`pos_weight`) y optimización de umbral de decisión por etiqueta en el conjunto *Devel*.

---

## 📊 Resultados y Comparativa

### 📈 Subtarea 1 — Grado de Severidad (Devel Set)

| Nivel de Modelo | F1-Macro | F1-Micro | Mild (F1) | Medium (F1) | High (F1) | Severe (F1) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **TF-IDF + LogReg (Baseline)** | **0.4885** | **0.9493** | **0.9822** | **0.2158** | **0.5894** | 0.1667 |
| **BETO Embeddings + LogReg** | 0.0780 | 0.0513 | 0.0780 | 0.0119 | 0.1835 | 0.0385 |
| **BETO Fine-Tuning (Focal Loss)** | 0.3481 | 0.8787 | 0.9398 | 0.0471 | 0.1702 | **0.2353** |

<p align="center">
  <img src="Informe_IEEE/eval_baseline_mc_LogReg.png" width="70%" alt="Matriz de Confusión Baseline ST1"/>
</p>

---

### 📈 Subtarea 2 — Tipos de Violencia (Devel Set)

| Nivel de Modelo | F1-Macro | F1-Micro | Hamming Loss | Econ. | Phys. | Prop. | Psych. | Sex. | Vic. | N/A |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **TF-IDF + OvR-SVM (Baseline)** | 0.7281 | 0.8095 | **0.0990** | **0.7807** | **0.8622** | 0.6549 | 0.8762 | **0.7987** | 0.4495 | 0.6747 |
| **BETO Embeddings + OvR-LR** | 0.6115 | 0.7039 | 0.1794 | 0.6374 | 0.7974 | 0.5119 | 0.8524 | 0.5495 | 0.3529 | 0.5785 |
| **BETO Fine-Tuning (DualPool)** | **0.7565** | **0.8242** | 0.1018 | 0.7635 | 0.8574 | **0.6885** | **0.9034** | 0.7391 | **0.5620** | **0.7816** |

<p align="center">
  <img src="Informe_IEEE/comparativa_f1macro_niveles.png" width="80%" alt="Comparativa F1-Macro por niveles"/>
</p>

> 💡 **Hallazgo Clave:** En la **Subtarea 2**, el fine-tuning de BETO supera consistentemente al baseline SVM (+2.84 pp F1-Macro), mostrando mejoras críticas en etiquetas minoritarias como **Vicarious (+11.25 pp)** y **N/A (+10.69 pp)**.

---

## 🔍 Análisis de Errores y Falsos Negativos Críticos

* **Falsos Negativos en Casos Severos (ST1):**
  * El soporte de la clase `Severe` en Devel es de solo 12 casos.
  * Los modelos presentan una tasa de falsos negativos críticos (`Severe` clasificado como `Mild` o `Medium`) del **58.3% al 83.3%**.
  * Causa: La longitud media de los textos *Severe* (169 palabras) a menudo excede la ventana de contexto estándar de 256 tokens y contiene vocabulario altamente específico de amenazas implícitas.

* **Falsos Negativos en Tipos de Violencia (ST2):**
  * La violencia `Vicarious` (vicaria) tuvo la mayor tasa de FN (**42.9%**), debido a que suele redactarse con descripciones indirectas sobre custodia de hijos o chantajes parentales.

---

## ⚖️ Consideraciones Éticas

1. **Herramienta de Asistencia, NO Decisor Autónomo:** Este sistema fue concebido exclusivamente como soporte de triaje para trabajadoras sociales y psicólogas, nunca para emisión de resoluciones automáticas.
2. **Protocolo de Alerta Temprana:** Ante cualquier texto donde la probabilidad predicha de `Severe` supere el **30%**, el sistema debe disparar una alerta prioritaria para revisión humana inmediata.
3. **Sesgo Regional:** El modelo está adaptado al dialecto del norte de México y debe reentrenarse si se despliega en otras regiones hispanohablantes.

---

## 📁 Estructura del Repositorio

```bash
├── Dataset Women Violence/          # Datasets anonimizados (Multiclass & Multilabel)
├── Imagenes/                        # Gráficos y visualizaciones generadas
├── Informe_IEEE/                    # Informe técnico en formato IEEE (LaTeX + PDF)
│   ├── main.tex                     # Código fuente LaTeX (IEEEtran conference)
│   ├── Informe Final PLN.pdf        # Paper final de 5 páginas compilado
│   ├── compilar.ps1                 # Script PowerShell para compilación automática
│   └── *.png                        # Figuras vectoriales/rasterizadas del paper
├── ColabAvanzado_ST1.py             # Pipeline completo autocontenido ST1 (Colab GPU)
├── ColabAvanzado_ST2.py             # Pipeline completo autocontenido ST2 (Colab GPU)
├── TrabajoPLNFinal.ipynb            # Jupyter Notebook interactivo principal
├── Trabajo.py                       # Script principal de ejecución
├── Resultados.txt                   # Registro de métricas y salidas de ejecución
└── README.md                        # Documentación principal del proyecto
```

---

## 🚀 Cómo Ejecutar

### 1. Ejecución en Google Colab
Abre [TrabajoPLNFinal.ipynb](TrabajoPLNFinal.ipynb) en Google Colab con entorno GPU activado (T4 o superior):
```bash
# Instalar dependencias requeridas
!pip install -q -U transformers datasets accelerate ftfy iterative-stratification scikit-learn
```

## 👤 Autor

* **Heidan Toribio Gil Figueroa**
  * *Escuela Profesional de Ingeniería Informática y de Sistemas*
  * *Universidad Nacional de San Antonio Abad del Cusco (UNSAAC), Perú*
  * Contacto: `221448@unsaac.edu.pe`
