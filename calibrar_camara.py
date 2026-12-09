"""Calibracion clasica de camara con tablero de ajedrez usando OpenCV y NumPy."""

import argparse
import cv2
import numpy as np


def construir_puntos_tablero(columnas: int, filas: int, tamano_cuadro: float) -> np.ndarray:
    """Genera las coordenadas 3D (Z=0) de las esquinas internas del tablero."""
    puntos_3d = np.zeros((filas * columnas, 3), dtype=np.float32)
    malla = np.mgrid[0:columnas, 0:filas].T.reshape(-1, 2)
    puntos_3d[:, :2] = malla * tamano_cuadro
    return puntos_3d


def calibrar_camara(
    columnas: int = 9,
    filas: int = 6,
    tamano_cuadro: float = 0.025,
    archivo_salida: str = "calibracion.npz",
) -> None:
    """Captura vistas del tablero desde la webcam, calibra la camara y guarda K y dist."""
    patron = (columnas, filas)
    puntos_patron = construir_puntos_tablero(columnas, filas, tamano_cuadro)
    criterio_subpix = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    puntos_objeto = []
    puntos_imagen = []
    tamano_imagen = None

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: no se pudo abrir la webcam.")
        return

    print("Calibracion de camara con tablero de ajedrez.")
    print("Controles: [ESPACIO] capturar vista valida | [q] o [ESC] calibrar y salir.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        tamano_imagen = (gris.shape[1], gris.shape[0])

        # Busqueda de esquinas internas del tablero de ajedrez
        encontrado, esquinas = cv2.findChessboardCorners(gris, patron, None)
        vista = frame.copy()

        if encontrado:
            esquinas_ref = cv2.cornerSubPix(gris, esquinas, (11, 11), (-1, -1), criterio_subpix)
            cv2.drawChessboardCorners(vista, patron, esquinas_ref, encontrado)
            estado = "Tablero detectado - Pulsa ESPACIO para capturar"
            color_estado = (0, 220, 0)
        else:
            esquinas_ref = None
            estado = "Buscando tablero de ajedrez..."
            color_estado = (0, 180, 255)

        cv2.putText(vista, estado, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color_estado, 2)
        cv2.putText(
            vista,
            f"Capturas: {len(puntos_imagen)} (recomendado >= 15)",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
        )
        cv2.imshow("Calibracion de camara", vista)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord(" ") and encontrado and esquinas_ref is not None:
            puntos_objeto.append(puntos_patron)
            puntos_imagen.append(esquinas_ref)
            print(f"Captura #{len(puntos_imagen)} guardada.")
        elif tecla in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(puntos_imagen) < 5 or tamano_imagen is None:
        print("Calibracion cancelada: se necesitan al menos 5 capturas validas.")
        return

    error_rms, matriz_k, coef_dist, _, _ = cv2.calibrateCamera(
        puntos_objeto, puntos_imagen, tamano_imagen, None, None
    )

    np.savez(archivo_salida, camera_matrix=matriz_k, dist_coeffs=coef_dist)
    print(f"\nCalibracion completada (error RMS: {error_rms:.4f} px).")
    print("Matriz de camara (K):\n", matriz_k)
    print("Coeficientes de distorsion:\n", coef_dist.ravel())
    print(f"Parametros guardados en: {archivo_salida}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrar camara con tablero de ajedrez.")
    parser.add_argument("--columnas", type=int, default=9, help="Esquinas internas horizontales.")
    parser.add_argument("--filas", type=int, default=6, help="Esquinas internas verticales.")
    parser.add_argument("--tamano-cuadro", type=float, default=0.025, help="Tamano del cuadro en metros.")
    parser.add_argument("--salida", type=str, default="calibracion.npz", help="Archivo .npz de salida.")
    args = parser.parse_args()

    calibrar_camara(
        columnas=args.columnas,
        filas=args.filas,
        tamano_cuadro=args.tamano_cuadro,
        archivo_salida=args.salida,
    )
