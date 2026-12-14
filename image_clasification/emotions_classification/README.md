# Clasificación de Emociones con Keras (`emotions_classification`)

Proyecto en Python con Keras y TensorFlow para clasificar imágenes faciales en 4 emociones (`angry`, `happy`, `sad`, `surprised`) usando *Transfer Learning* con `MobileNetV2`.

## Estructura del proyecto

```text
emotions_classification/
├── 0_clean_files.py              # Limpieza de imágenes inválidas/corruptas
├── 1_initial_model.py            # Carga del dataset y visualización 3x3
├── 2_emotion_classification.py   # Entrenamiento (MobileNetV2) e inferencia
├── requirements.txt              # Dependencias del proyecto
└── Emotions/                     # Dataset organizado por carpetas de clase
    ├── angry/
    ├── happy/
    ├── sad/
    └── surprised/
```

---

## Requisitos previos

- **Python 3** (con `pip` y `venv`).
- **`curl`** (incluido por defecto en Linux, macOS y Windows 10/11).
- Herramienta para descomprimir archivos `.zip` (`unzip`, `tar`, `Expand-Archive` o el módulo `zipfile` de Python).

---

## 1. Setup inicial

Ubícate en la carpeta del proyecto (`emotions_classification`) y crea un entorno virtual para instalar las dependencias listadas en `requirements.txt`:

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

Ejecuta los comandos **dentro de la misma carpeta donde estés parado** (`emotions_classification/`) para descargar `emotions.zip` desde Kaggle y extraer su contenido en la carpeta actual (`.`).

### Linux / macOS (Bash / Zsh)
```bash
curl -L -o ./emotions.zip \
  https://www.kaggle.com/api/v1/datasets/download/eduardoaog/emotions
unzip ./emotions.zip -d .
```

> Si no tienes `unzip` instalado, puedes extraerlo con Python:
> ```bash
> python3 -m zipfile -e ./emotions.zip .
> ```

### Windows (PowerShell)
> En Windows PowerShell, `curl` es un alias de `Invoke-WebRequest`; usa `curl.exe` para ejecutar `curl` directamente.

```powershell
curl.exe -L -o .\emotions.zip `
  https://www.kaggle.com/api/v1/datasets/download/eduardoaog/emotions
Expand-Archive -Path .\emotions.zip -DestinationPath . -Force
```

### Windows (CMD)
```cmd
curl -L -o .\emotions.zip https://www.kaggle.com/api/v1/datasets/download/eduardoaog/emotions
tar -xf .\emotions.zip
```

### Opción universal (cualquier SO con Python instalado)
Una vez descargado `./emotions.zip` con `curl`, la extracción siempre funciona en la carpeta actual con:

```bash
python -m zipfile -e ./emotions.zip .
```

*(Opcional)* Después de extraer, puedes eliminar el archivo comprimido:
- **Linux / macOS:** `rm ./emotions.zip`
- **Windows (PowerShell):** `Remove-Item .\emotions.zip`
- **Windows (CMD):** `del .\emotions.zip`

> **Importante:** al terminar, verifica que exista la carpeta `Emotions/` (con `E` mayúscula) directamente dentro de `emotions_classification/`, conteniendo las 4 subcarpetas: `angry/`, `happy/`, `sad/` y `surprised/`. Si al descomprimir se crea como `emotions/` (minúscula) o con una carpeta intermedia, renómbrala/muévela para que quede exactamente como `Emotions/`.

---

## 3. Pasos de ejecución por archivo

Ejecuta los scripts en orden desde la raíz del proyecto (`emotions_classification/`) con el entorno virtual activado:

### Paso 0: `0_clean_files.py`
```bash
python 0_clean_files.py
```
- **Qué hace:** Recorre las subcarpetas `angry`, `happy`, `sad` y `surprised` dentro de `Emotions/` y verifica la cabecera de cada archivo (PNG o JPEG/JFIF).
- **Resultado:** Elimina los archivos no válidos o corruptos e imprime cuántos archivos fueron borrados (`Deleted X images.`).

### Paso 1: `1_initial_model.py`
```bash
python 1_initial_model.py
```
- **Qué hace:** Carga las imágenes desde `Emotions/` con `keras.utils.image_dataset_from_directory` (tamaño `96x96`, `batch_size=32`, división 80% entrenamiento / 20% validación).
- **Resultado:** Muestra una ventana con un grid de `3x3` imágenes de entrenamiento y su nombre de clase (`angry`, `happy`, `sad`, `surprised`) para comprobar que el dataset y las etiquetas se cargaron correctamente.

### Paso 2: `2_emotion_classification.py`
```bash
python 2_emotion_classification.py
```
- **Qué hace:**
  1. Carga el dataset `Emotions/` (`96x96`, `batch_size=64`, split 80/20).
  2. Define *Data Augmentation* (`RandomFlip("horizontal")` y `RandomRotation(0.1)`). La línea `train_ds.map(...)` está comentada por defecto para entrenar más rápido inicialmente; puedes descomentarla si deseas aplicarlo al entrenamiento.
  3. Construye un modelo de *Transfer Learning* con `MobileNetV2` (`weights="imagenet"`, base congelada) y una capa densa final para las 4 clases.
  4. Entrena durante `10` épocas con `Adam(1e-3)` y `SparseCategoricalCrossentropy(from_logits=True)`, guardando los mejores pesos según `val_loss` en `best_model_mobilenet.keras`.
- **Resultado:** Al finalizar el entrenamiento, carga la imagen de ejemplo `Emotions/surprised/im7.png` (puedes cambiar la ruta dentro del script), la muestra en pantalla e imprime en consola la probabilidad porcentual para cada una de las 4 emociones.
