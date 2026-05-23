# NeuroDx — Alzheimer MRI Classifier

Aplicación web para clasificar volúmenes MRI como **Non-Demented** o **Very Mild Dementia**
usando los modelos ResNet-2D y ResNet-3D entrenados sobre OASIS-1.

---

## Estructura del proyecto

```
alzheimer_app/
├── app.py                  ← Backend Flask (inference + rutas)
├── download_models.py      ← Script para bajar los .pth desde Drive
├── requirements.txt
├── models/                 ← Aquí van los checkpoints .pth
│   ├── best_dcgan_aug_resnet18.pth       (modelo 2D — ejemplo)
│   └── resnet18_dcgan_aug_best.pth       (modelo 3D — ejemplo)
└── templates/
    └── index.html          ← Frontend
```

---

## 1. Instalar dependencias

```bash
pip install -r requirements.txt
```

---

## 2. Cargar los modelos desde Google Drive

### Opción A — Script automático (recomendado)

1. Abre `download_models.py` y edita la sección `MODELS`:

   ```python
   MODELS = {
       "best_dcgan_aug_resnet18.pth": "https://drive.google.com/file/d/TU_ID_2D/view?usp=sharing",
       "resnet18_dcgan_aug_best.pth": "https://drive.google.com/file/d/TU_ID_3D/view?usp=sharing",
   }
   ```

2. Para obtener el link correcto:
   - En Google Drive, clic derecho sobre el `.pth` → **Compartir** → **Cualquier persona con el enlace** → **Copiar enlace**.
   - Pega esa URL en el diccionario.

3. Ejecuta:
   ```bash
   python download_models.py
   ```

### Opción B — Copiar manualmente

Copia los archivos `.pth` directamente a la carpeta `models/` con los nombres exactos
que aparecen en `app.py`:

```python
MODEL_2D_PATH = os.path.join("models", "best_dcgan_aug_resnet18.pth")
MODEL_3D_PATH = os.path.join("models", "resnet18_dcgan_aug_best.pth")
```

Si tus archivos tienen otro nombre, edita esas dos variables en `app.py`.

---

## 3. Ajustar nombres de checkpoint en app.py

Los checkpoints del modelo 2D se guardan como:

```
best_{experiment_name}_{model_name}.pth
# Ej: best_dcgan_aug_resnet18.pth
```

Los checkpoints del modelo 3D se guardan como:

```
{model_name}_{scenario_name}_best.pth
# Ej: resnet18_dcgan_aug_best.pth
```

Edita `MODEL_2D_PATH` y `MODEL_3D_PATH` en `app.py` para que coincidan con tus archivos.

---

## 4. Ejecutar la aplicación

```bash
python app.py
```

Abre el navegador en: **http://localhost:5000**

---

## 5. Uso

1. El panel de estado muestra si cada modelo está disponible (verde) o falta (rojo).
2. Elige **ResNet-2D** (rápido, por slices) o **ResNet-3D** (volumen completo).
3. Arrastra un archivo `.nii`, `.nii.gz` o `.npy` a la zona de carga.
4. Clic en **Clasificar volumen**.
5. El resultado muestra la etiqueta, probabilidades y metadatos.

---

## Formatos de entrada soportados

| Formato | Descripción |
|---------|-------------|
| `.nii` / `.nii.gz` | NIfTI (reales y sintéticos HA-GAN) |
| `.npy` | Arrays NumPy preprocesados (VMD reales) |
| `.hdr` | Analyze 7.5 (sanos OASIS) — *requiere el `.img` adjunto* |

---

## Notas de arquitectura

- El **modelo 2D** recibe slices axiales de 128×128×3 (RGB simulado) y agrega las predicciones por sujeto.
- El **modelo 3D** recibe el volumen reescalado a 64×64×64 con z-score por instancia.
- El umbral óptimo se lee directamente del checkpoint (`optimal_threshold`).
