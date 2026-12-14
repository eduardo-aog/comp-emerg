# Clasificación de Imágenes: Perros vs. Gatos (`cats_vs_dogs`)

Proyecto de clasificación binaria de imágenes de perros y gatos utilizando Keras y TensorFlow, desde la limpieza del dataset hasta el entrenamiento de una CNN propia y *Transfer Learning* con `MobileNetV2`.

---

## Requisitos previos

- **Python 3** (con `pip` y `venv`).
- **`curl`** (incluido por defecto en Linux, macOS y Windows 10/11).
- Herramienta para descomprimir archivos `.zip` (`unzip`, `tar`, `Expand-Archive` o el módulo `zipfile` de Python).

---

## 1. Setup del entorno

Ubícate en la carpeta del proyecto (`cats_vs_dogs`) y crea un entorno virtual para instalar las dependencias listadas en `requirements.txt`.

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Windows (CMD)

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. Descarga y extracción del dataset

Ejecuta los comandos **dentro de la misma carpeta donde estés parado** (la carpeta del proyecto) para descargar `dog-and-cat-classification-dataset.zip` desde Kaggle y extraer su contenido en la carpeta actual (`.`).

### Linux / macOS (Bash / Zsh)

```bash
curl -L -o ./dog-and-cat-classification-dataset.zip \
  https://www.kaggle.com/api/v1/datasets/download/bhavikjikadara/dog-and-cat-classification-dataset
unzip ./dog-and-cat-classification-dataset.zip -d .
```

> Si no tienes `unzip` instalado, puedes extraerlo con Python:
> ```bash
> python3 -m zipfile -e ./dog-and-cat-classification-dataset.zip .
> ```

### Windows (PowerShell)

> En Windows PowerShell, `curl` es un alias de `Invoke-WebRequest`; usa `curl.exe` para ejecutar `curl` directamente.

```powershell
curl.exe -L -o .\dog-and-cat-classification-dataset.zip `
  https://www.kaggle.com/api/v1/datasets/download/bhavikjikadara/dog-and-cat-classification-dataset
Expand-Archive -Path .\dog-and-cat-classification-dataset.zip -DestinationPath . -Force
```

### Windows (CMD)

```cmd
curl -L -o .\dog-and-cat-classification-dataset.zip https://www.kaggle.com/api/v1/datasets/download/bhavikjikadara/dog-and-cat-classification-dataset
tar -xf .\dog-and-cat-classification-dataset.zip
```

### Opción universal (cualquier SO con Python instalado)

Una vez descargado el `.zip` con `curl`, la extracción siempre funciona en la carpeta actual con:

```bash
python -m zipfile -e ./dog-and-cat-classification-dataset.zip .
```

*(Opcional)* Después de extraer, puedes eliminar el archivo comprimido:
- **Linux / macOS:** `rm ./dog-and-cat-classification-dataset.zip`
- **Windows (PowerShell):** `Remove-Item .\dog-and-cat-classification-dataset.zip`
- **Windows (CMD):** `del .\dog-and-cat-classification-dataset.zip`

Al extraer en la carpeta actual debe quedar la carpeta `PetImages/` con las subcarpetas `Cat/` y `Dog/`:

```text
cats_vs_dogs/
├── PetImages/
│   ├── Cat/
│   └── Dog/
├── 0_clean_files.py
├── 1_initial_model.py
├── 2_second_model.py
├── 3_third_model.py
└── requirements.txt
```

---

## 3. Pasos de ejecución

Con el entorno virtual activado y el dataset extraído en la carpeta actual, ejecuta los scripts en orden:

### Paso 0: Limpiar imágenes corruptas

Recorre `PetImages/Cat` y `PetImages/Dog`, verifica el encabezado `JFIF` y elimina las imágenes corruptas o en formatos no válidos:

```bash
python 0_clean_files.py
```

### Paso 1: Explorar y verificar el dataset

Carga `PetImages` con `keras.utils.image_dataset_from_directory` (división 80% entrenamiento / 20% validación, tamaño `96x96`, `batch_size=32`) y muestra una cuadrícula `3x3` de ejemplo con `matplotlib`:

```bash
python 1_initial_model.py
```

### Paso 2: Entrenar CNN desde cero

Entrena una red convolucional propia sobre `PetImages` (`180x180`, `batch_size=64`) con *data augmentation* (`RandomFlip`, `RandomRotation`), `Dropout(0.3)`, `Adam(3e-4)` y `BinaryCrossentropy(from_logits=True)` durante 10 épocas. Guarda el mejor modelo en `best_model.keras` y realiza una predicción sobre `PetImages/Cat/100.jpg`:

```bash
python 2_second_model.py
```

### Paso 3: Entrenar con Transfer Learning (`MobileNetV2`)

Utiliza `MobileNetV2` preentrenada en `imagenet` (con pesos congelados) sobre `PetImages` (`160x160`, `batch_size=64`), con *data augmentation* (`RandomRotation`, `RandomZoom`, `RandomFlip`), `Dropout(0.5)` y `Adam(1e-3)` durante 10 épocas. Guarda el mejor modelo en `best_model_mobilenet.keras` y realiza una predicción sobre `PetImages/Cat/100.jpg` (puedes cambiar la ruta de prueba dentro del script):

```bash
python 3_third_model.py
```
