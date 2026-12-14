# Clasificación de imágenes con Keras (`image_clasification`)

Módulo de clasificación de imágenes con **Keras** y **TensorFlow**. Parte del flujo oficial de clasificación de imágenes desde cero (`image_dataset_from_directory`, estandarización y *data augmentation*) y evoluciona hacia *Transfer Learning* con `MobileNetV2` aplicado a clasificación binaria y multiclase.

- Documentación oficial de referencia: [Keras - Image classification from scratch](https://keras.io/examples/vision/image_classification_from_scratch/)

---

## Estructura del módulo

```text
image_clasification/
├── README.md
├── requirements.txt              # Dependencias compartidas
├── cats_vs_dogs/                 # Proyecto 1: Clasificación binaria (Cat / Dog)
│   ├── README.md
│   ├── requirements.txt
│   ├── 0_clean_files.py
│   ├── 1_initial_model.py
│   ├── 2_second_model.py
│   └── 3_third_model.py
└── emotions_classification/      # Proyecto 2: Clasificación multiclase (4 emociones)
    ├── README.md
    ├── requirements.txt
    ├── 0_clean_files.py
    ├── 1_initial_model.py
    └── 2_emotion_classification.py
```

---

## Proyectos incluidos

1. **Perros vs. Gatos (`cats_vs_dogs/`):** limpieza de imágenes corruptas, exploración visual del dataset, entrenamiento de una CNN propia desde cero y *Transfer Learning* con `MobileNetV2`.
   - Guía paso a paso: [`cats_vs_dogs/README.md`](cats_vs_dogs/README.md)
   - Dataset (Kaggle): [Dog and Cat Classification Dataset](https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset/)

2. **Clasificación de Emociones (`emotions_classification/`):** clasificación multiclase en 4 emociones (`angry`, `happy`, `sad`, `surprised`) utilizando *Transfer Learning* con `MobileNetV2`.
   - Guía paso a paso: [`emotions_classification/README.md`](emotions_classification/README.md)
   - Dataset (Kaggle): [Emotions Dataset](https://www.kaggle.com/datasets/eduardoaog/emotions)
