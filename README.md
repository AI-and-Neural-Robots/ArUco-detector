# Interacción con un objeto marcado

Proyecto universitario de visión por computador clásica usando únicamente **OpenCV** y **NumPy** (sin machine learning). Detecta un marcador ArUco (`DICT_4X4_50`, ID `0`) en tiempo real desde la webcam, estima su pose 3D y su velocidad lineal suavizada, y superpone sus ejes y un cubo virtual.

## Archivos

- `generar_marcador.py`: genera la imagen `marcador_aruco_0.png` (`DICT_4X4_50`, ID `0`) lista para imprimir.
- `calibrar_camara.py`: calibra la webcam con un tablero de ajedrez y guarda `calibracion.npz` (`camera_matrix` y `dist_coeffs`).
- `main.py`: captura video de la webcam, detecta el marcador, calcula pose 3D y velocidad, y muestra la visualización con panel lateral.
- `requirements.txt`: dependencias (`opencv-python` y `numpy`).

## Cómo ejecutarlo

1. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```
2. Generar e imprimir el marcador:
   ```bash
   python generar_marcador.py
   ```
   Mide el lado negro del marcador impreso en metros (por ejemplo `0.05` para 5 cm).
3. *(Opcional recomendado)* Calibrar la cámara con un tablero de ajedrez (por defecto 9x6 esquinas internas, cuadros de 0.025 m):
   ```bash
   python calibrar_camara.py --columnas 9 --filas 6 --tamano-cuadro 0.025
   ```
   Pulsa **ESPACIO** para capturar ~15 vistas desde distintos ángulos y **q** o **ESC** para calcular y guardar `calibracion.npz`. Si no existe `calibracion.npz`, `main.py` usará parámetros aproximados y mostrará un aviso.
4. Ejecutar el seguimiento en tiempo real:
   ```bash
   python main.py --tamano 0.05
   ```
   Pulsa **q** o **ESC** para salir.

## Flujo del algoritmo

1. **Detección**: se convierte cada frame a escala de grises y `cv2.aruco.ArucoDetector` localiza las 4 esquinas (keypoints) del marcador `DICT_4X4_50` con ID `0`. Con ellas se calcula el centro `(x, y)` y su desplazamiento `(dx, dy)` respecto al centro de la imagen.
2. **Estimación de pose (`cv2.solvePnP`)**: conociendo el tamaño físico del marcador, se asocian sus 4 esquinas 3D en el plano `Z = 0` con las 4 esquinas 2D detectadas, usando `SOLVEPNP_IPPE_SQUARE` y los parámetros intrínsecos de la cámara (`K`, distorsión).
3. **Matriz `R` y vector `t`**: `solvePnP` devuelve la rotación `rvec` y traslación `tvec`. Con `cv2.Rodrigues` se convierte `rvec` en la matriz de rotación `R` (3×3), de la cual se extraen los ángulos `yaw`, `pitch` y `roll`. El vector `t` indica directamente la posición 3D `(X, Y, Z)` del centro del marcador respecto a la cámara (en metros), y permite proyectar los ejes XYZ y el cubo virtual.
4. **Velocidad `(vx, vy, vz)`**: se calcula como la diferencia de posición entre frames consecutivos dividida entre el tiempo transcurrido `(t_actual - t_anterior) / dt` (en m/s) y se aplica un filtro exponencial (`ALPHA_VELOCIDAD`) para reducir el ruido de medición.
