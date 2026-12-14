# Computación Emergente - Repositorio académico

Repositorio de la materia **Computación Emergente**.

## Integrantes
- Eduardo Orozco
- Oscar Wu
- Wafa Alhamra
- Nestor Carreño
- Wilfredo Álvarez
- Jorge Fattal

---

## Estructura del repositorio

```text
comp-emerg/
├── README.md
└── image_clasification/
    ├── README.md
    ├── requirements.txt
    ├── cats_vs_dogs/               # Clasificación binaria (Perros vs. Gatos)
    │   ├── README.md
    │   ├── requirements.txt
    │   ├── 0_clean_files.py
    │   ├── 1_initial_model.py
    │   ├── 2_second_model.py
    │   └── 3_third_model.py
    └── emotions_classification/    # Clasificación multiclase de emociones (4 clases)
        ├── README.md
        ├── requirements.txt
        ├── 0_clean_files.py
        ├── 1_initial_model.py
        └── 2_emotion_classification.py
```

---

## Proyectos

### 1. Clasificación de Imágenes (`image_clasification/`)
Módulo enfocado en visión por computador con **Keras** y **TensorFlow**, partiendo del flujo oficial de clasificación de imágenes desde cero hasta *Transfer Learning* con `MobileNetV2`.

- Guía base del módulo: [`image_clasification/README.md`](image_clasification/README.md)
- Documentación oficial de referencia: [Keras - Image classification from scratch](https://keras.io/examples/vision/image_classification_from_scratch/)

#### a) Perros vs. Gatos (`image_clasification/cats_vs_dogs/`)
Clasificación binaria de imágenes (`Cat` / `Dog`) que cubre:
1. Limpieza de imágenes corruptas o inválidas (`0_clean_files.py`).
2. Carga y visualización exploratoria del dataset (`1_initial_model.py`).
3. Entrenamiento de una CNN propia desde cero con *data augmentation* (`2_second_model.py`).
4. *Transfer Learning* con `MobileNetV2` preentrenada en ImageNet (`3_third_model.py`).

- **Instrucciones detalladas:** [`image_clasification/cats_vs_dogs/README.md`](image_clasification/cats_vs_dogs/README.md)
- **Dataset (Kaggle):** [Dog and Cat Classification Dataset](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset/)

#### b) Clasificación de Emociones (`image_clasification/emotions_classification/`)
Clasificación multiclase de expresiones faciales en 4 categorías (`angry`, `happy`, `sad`, `surprised`) utilizando *Transfer Learning* con `MobileNetV2`:
1. Limpieza y validación de encabezados PNG/JPEG (`0_clean_files.py`).
2. Carga del dataset y verificación visual (`1_initial_model.py`).
3. Entrenamiento e inferencia con `MobileNetV2` (`2_emotion_classification.py`).

- **Instrucciones detalladas:** [`image_clasification/emotions_classification/README.md`](image_clasification/emotions_classification/README.md)
- **Dataset (Kaggle):** [Emotions Dataset](https://www.kaggle.com/datasets/eduardoaog/emotions)

---

## Requisitos generales

- **Python 3** (con `pip` y `venv`).
- Las dependencias de cada proyecto están definidas en su respectivo `requirements.txt` (`keras`, `tensorflow`, `numpy`, `matplotlib`, `pillow`, etc.).
- Los datasets, entornos virtuales, archivos `.zip` y pesos entrenados (`*.keras`) están excluidos del repositorio mediante `.gitignore`; consulta el `README.md` de cada subproyecto para descargarlos y ejecutarlos paso a paso.
