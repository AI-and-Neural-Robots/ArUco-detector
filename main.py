"""Interaccion con un objeto marcado (ArUco DICT_4X4_50, ID 0) usando OpenCV y NumPy."""

import argparse
import os
import time
import cv2
import numpy as np

ID_MARCADOR = 0
TAMANO_MARCADOR_M = 0.05  # Tamano configurable por defecto (en metros)
ALPHA_VELOCIDAD = 0.25    # Factor de suavizado exponencial para (vx, vy, vz)


def cargar_calibracion(ancho: int, alto: int, ruta: str = "calibracion.npz") -> tuple[np.ndarray, np.ndarray, bool]:
    """Carga K y coeficientes de distorsion, o estima parametros aproximados si no existen."""
    if os.path.exists(ruta):
        datos = np.load(ruta)
        return datos["camera_matrix"], datos["dist_coeffs"], True

    # Aproximacion de camara estenopeica cuando no hay archivo de calibracion
    focal = float(ancho)
    matriz_k = np.array(
        [[focal, 0.0, ancho / 2.0], [0.0, focal, alto / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    coef_dist = np.zeros((5, 1), dtype=np.float64)
    print(f"Aviso: no se encontro '{ruta}'. Usando parametros de camara aproximados.")
    return matriz_k, coef_dist, False


def rotacion_a_euler(matriz_r: np.ndarray) -> tuple[float, float, float]:
    """Convierte la matriz de rotacion 3x3 en angulos (yaw, pitch, roll) en grados."""
    sy = np.hypot(matriz_r[0, 0], matriz_r[1, 0])
    if sy > 1e-6:
        roll = np.degrees(np.arctan2(matriz_r[2, 1], matriz_r[2, 2]))
        pitch = np.degrees(np.arctan2(-matriz_r[2, 0], sy))
        yaw = np.degrees(np.arctan2(matriz_r[1, 0], matriz_r[0, 0]))
    else:
        roll = np.degrees(np.arctan2(-matriz_r[1, 2], matriz_r[1, 1]))
        pitch = np.degrees(np.arctan2(-matriz_r[2, 0], sy))
        yaw = 0.0
    return float(yaw), float(pitch), float(roll)


def estimar_pose(
    esquinas: np.ndarray,
    tamano_m: float,
    matriz_k: np.ndarray,
    coef_dist: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Calcula la pose 3D del marcador usando cv2.solvePnP."""
    mitad = tamano_m / 2.0
    # Puntos 3D de las 4 esquinas en el sistema del marcador (orden horario desde arriba-izquierda)
    puntos_3d = np.array(
        [[-mitad, mitad, 0.0], [mitad, mitad, 0.0], [mitad, -mitad, 0.0], [-mitad, -mitad, 0.0]],
        dtype=np.float32,
    )
    _, rvec, tvec = cv2.solvePnP(
        puntos_3d, esquinas, matriz_k, coef_dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    matriz_r, _ = cv2.Rodrigues(rvec)
    angulos = rotacion_a_euler(matriz_r)
    return rvec, tvec, matriz_r, angulos


def dibujar_cubo(
    frame: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    tamano_m: float,
    matriz_k: np.ndarray,
    coef_dist: np.ndarray,
) -> None:
    """Proyecta y dibuja un cubo virtual sobre el marcador."""
    m = tamano_m / 2.0
    vertices_3d = np.array(
        [
            [-m, m, 0.0], [m, m, 0.0], [m, -m, 0.0], [-m, -m, 0.0],
            [-m, m, tamano_m], [m, m, tamano_m], [m, -m, tamano_m], [-m, -m, tamano_m],
        ],
        dtype=np.float32,
    )
    puntos_2d, _ = cv2.projectPoints(vertices_3d, rvec, tvec, matriz_k, coef_dist)
    pts = np.round(puntos_2d.reshape(-1, 2)).astype(np.int32)

    # Base, pilares verticales y cara superior del cubo
    for i in range(4):
        j = (i + 1) % 4
        cv2.line(frame, tuple(pts[i]), tuple(pts[j]), (0, 220, 0), 2)
        cv2.line(frame, tuple(pts[i]), tuple(pts[i + 4]), (255, 180, 0), 2)
        cv2.line(frame, tuple(pts[i + 4]), tuple(pts[j + 4]), (0, 255, 255), 2)


def construir_panel(alto: int, datos: dict | None, calibrado: bool) -> np.ndarray:
    """Genera un panel lateral legible con los valores calculados sin tapar el video."""
    panel = np.full((alto, 380, 3), 24, dtype=np.uint8)
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    y = 26
    paso = 23

    def escribir(texto: str, color: tuple[int, int, int] = (235, 235, 235), escala: float = 0.5) -> None:
        nonlocal y
        cv2.putText(panel, texto, (14, y), fuente, escala, color, 1, cv2.LINE_AA)
        y += paso

    escribir("INTERACCION OBJETO MARCADO (ID 0)", (120, 220, 255), 0.55)
    if not calibrado:
        escribir("AVISO: Calibracion aproximada", (0, 170, 255), 0.48)
    else:
        escribir("Calibracion: cargada (calibracion.npz)", (100, 230, 130), 0.48)

    y += 4
    if datos is None:
        escribir("Estado: MARCADOR NO DETECTADO", (70, 70, 255), 0.54)
        escribir("Muestra el marcador DICT_4X4_50 (ID 0)", (180, 180, 180), 0.46)
        return panel

    cx, cy = datos["centro"]
    dx, dy = datos["desplazamiento"]
    tx, ty, tz = datos["t"]
    yaw, pitch, roll = datos["euler"]
    vx, vy, vz = datos["velocidad"]
    matriz_r = datos["R"]

    escribir(f"Centro (x, y): ({cx:.1f}, {cy:.1f}) px")
    escribir(f"Desplaz. (dx, dy): ({dx:+.1f}, {dy:+.1f}) px")
    escribir("Keypoints (esquinas px):", (170, 210, 255))
    for i, (ex, ey) in enumerate(datos["esquinas"]):
        escribir(f"  E{i}: ({ex:.1f}, {ey:.1f})", (210, 210, 210), 0.46)

    y += 2
    escribir(f"Pos 3D / t (m): ({tx:+.3f}, {ty:+.3f}, {tz:+.3f})")
    escribir(f"Yaw/Pitch/Roll: ({yaw:+.1f}, {pitch:+.1f}, {roll:+.1f}) deg")
    escribir("Matriz R:", (170, 210, 255))
    for fila in matriz_r:
        escribir(f"  [{fila[0]:+.3f}  {fila[1]:+.3f}  {fila[2]:+.3f}]", (210, 210, 210), 0.46)

    y += 2
    escribir(f"Vel (m/s): ({vx:+.3f}, {vy:+.3f}, {vz:+.3f})", (120, 255, 160))
    return panel


def procesar_frame(
    frame: np.ndarray,
    detector: cv2.aruco.ArucoDetector,
    tamano_m: float,
    matriz_k: np.ndarray,
    coef_dist: np.ndarray,
    calibrado: bool,
    t_anterior: np.ndarray | None,
    vel_suave: np.ndarray | None,
    dt: float,
) -> tuple[np.ndarray, dict | None, np.ndarray | None, np.ndarray | None]:
    """Detecta el marcador, estima pose y velocidad, y dibuja la visualizacion."""
    vista = frame.copy()
    alto, ancho = vista.shape[:2]
    cx_frame, cy_frame = ancho / 2.0, alto / 2.0

    # Cruz de referencia en el centro del frame
    cv2.drawMarker(
        vista, (int(cx_frame), int(cy_frame)), (180, 180, 180), cv2.MARKER_CROSS, 16, 1
    )

    gris = cv2.cvtColor(vista, cv2.COLOR_BGR2GRAY)
    esquinas_lista, ids, _ = detector.detectMarkers(gris)

    datos = None
    if ids is not None:
        indices = np.where(ids.flatten() == ID_MARCADOR)[0]
        if len(indices) > 0:
            esquinas = esquinas_lista[indices[0]][0]
            centro_x, centro_y = np.mean(esquinas, axis=0)
            dx = centro_x - cx_frame
            dy = centro_y - cy_frame

            rvec, tvec, matriz_r, angulos = estimar_pose(esquinas, tamano_m, matriz_k, coef_dist)
            t_actual = tvec.reshape(3).astype(np.float64)

            # Velocidad 3D suavizada: (t_actual - t_anterior) / dt
            if t_anterior is not None and dt > 0.0:
                vel_inst = (t_actual - t_anterior) / dt
                if vel_suave is None:
                    vel_suave = vel_inst
                else:
                    vel_suave = ALPHA_VELOCIDAD * vel_inst + (1.0 - ALPHA_VELOCIDAD) * vel_suave
            else:
                vel_suave = np.zeros(3, dtype=np.float64)

            t_anterior = t_actual

            # Dibujar keypoints (4 esquinas), centro, vector (dx, dy), cubo y ejes XYZ
            for i, (ex, ey) in enumerate(esquinas):
                pt = (int(round(ex)), int(round(ey)))
                cv2.circle(vista, pt, 5, (0, 0, 255), -1)
                cv2.putText(vista, f"E{i}", (pt[0] + 5, pt[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

            pt_centro = (int(round(centro_x)), int(round(centro_y)))
            cv2.circle(vista, pt_centro, 5, (255, 0, 255), -1)
            cv2.line(vista, (int(cx_frame), int(cy_frame)), pt_centro, (255, 0, 255), 1)

            dibujar_cubo(vista, rvec, tvec, tamano_m, matriz_k, coef_dist)
            cv2.drawFrameAxes(vista, matriz_k, coef_dist, rvec, tvec, tamano_m * 0.75)

            datos = {
                "centro": (float(centro_x), float(centro_y)),
                "desplazamiento": (float(dx), float(dy)),
                "esquinas": esquinas,
                "R": matriz_r,
                "t": t_actual,
                "euler": angulos,
                "velocidad": vel_suave,
            }

    if datos is None:
        t_anterior = None
        vel_suave = None
        cv2.putText(
            vista,
            "Marcador ArUco ID 0 no detectado",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 0, 255),
            2,
        )

    # Asegura altura minima del panel para que todos los datos sean legibles
    alto_salida = max(alto, 440)
    if alto < alto_salida:
        relleno = np.zeros((alto_salida - alto, ancho, 3), dtype=np.uint8)
        vista = np.vstack((vista, relleno))

    panel = construir_panel(alto_salida, datos, calibrado)
    return np.hstack((vista, panel)), datos, t_anterior, vel_suave


def main() -> None:
    parser = argparse.ArgumentParser(description="Seguimiento 3D de marcador ArUco (ID 0).")
    parser.add_argument(
        "--tamano",
        type=float,
        default=TAMANO_MARCADOR_M,
        help="Tamano real del lado del marcador en metros (ej. 0.05).",
    )
    args = parser.parse_args()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: no se pudo abrir la webcam.")
        return

    ok, primer_frame = cap.read()
    if not ok:
        print("Error: no se pudo leer un frame de la webcam.")
        cap.release()
        return

    alto, ancho = primer_frame.shape[:2]
    matriz_k, coef_dist, calibrado = cargar_calibracion(ancho, alto)

    diccionario = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(diccionario, cv2.aruco.DetectorParameters())

    t_anterior = None
    vel_suave = None
    tiempo_anterior = time.perf_counter()

    print("Ejecutando seguimiento. Pulsa 'q' o 'ESC' para salir.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        tiempo_actual = time.perf_counter()
        dt = tiempo_actual - tiempo_anterior
        tiempo_anterior = tiempo_actual

        salida, _, t_anterior, vel_suave = procesar_frame(
            frame, detector, args.tamano, matriz_k, coef_dist, calibrado, t_anterior, vel_suave, dt
        )
        cv2.imshow("Interaccion con objeto marcado", salida)

        if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
