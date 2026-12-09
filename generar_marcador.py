"""Genera e imprime en disco el marcador ArUco (DICT_4X4_50, id 0) listo para imprimir."""

import argparse
import cv2
import numpy as np


def generar_marcador(id_marcador: int = 0, tamano_px: int = 600, ruta_salida: str = "marcador_aruco_0.png") -> None:
    """Genera un marcador ArUco con borde blanco para facilitar su deteccion."""
    diccionario = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marcador = cv2.aruco.generateImageMarker(diccionario, id_marcador, tamano_px)

    # Agregamos un margen blanco alrededor (quiet zone) para mejorar la deteccion al imprimir
    margen = int(tamano_px * 0.15)
    lienzo = np.full((tamano_px + 2 * margen, tamano_px + 2 * margen), 255, dtype=np.uint8)
    lienzo[margen : margen + tamano_px, margen : margen + tamano_px] = marcador

    cv2.imwrite(ruta_salida, lienzo)
    print(f"Marcador DICT_4X4_50 (ID {id_marcador}) guardado en: {ruta_salida}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generar marcador ArUco DICT_4X4_50 (ID 0).")
    parser.add_argument("--tamano-px", type=int, default=600, help="Tamano del marcador en pixeles (sin margen).")
    parser.add_argument("--salida", type=str, default="marcador_aruco_0.png", help="Archivo PNG de salida.")
    args = parser.parse_args()

    generar_marcador(id_marcador=0, tamano_px=args.tamano_px, ruta_salida=args.salida)
