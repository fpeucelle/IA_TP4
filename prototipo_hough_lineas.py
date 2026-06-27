"""Deteccion de rectas con Transformada de Hough probabilistica.

Modelo teorico usado:
    Una recta puede representarse en coordenadas polares como

        rho = x * cos(theta) + y * sin(theta)

    OpenCV implementa una version probabilistica con cv2.HoughLinesP, que
    devuelve segmentos (x1, y1, x2, y2) en vez de rectas infinitas.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ============================================================================
# 1. CONFIGURACION DEL EXPERIMENTO
# ============================================================================

ARCHIVO_SALIDA = "analisis_hough_bloque_motor.png"
MOSTRAR_RECTANGULO_ROI = True

# ROI: recorta la region donde se espera encontrar las rectas principales.
ROI_X_MIN = 0.45
ROI_X_MAX = 0.98
ROI_Y_MIN = 0.10
ROI_Y_MAX = 0.80

# Preprocesado clasico antes de Hough: suavizado + detector de bordes.
GAUSSIAN_KERNEL_SIZE = 5
GAUSSIAN_SIGMA = 0
CANNY_THRESHOLD1 = 20
CANNY_THRESHOLD2 = 70
CANNY_APERTURE_SIZE = 3

# Parametros centrales de la Transformada de Hough probabilistica.
HOUGH_RHO = 1                # Resolucion de rho en pixeles.
HOUGH_THETA = np.pi / 180    # Resolucion angular: 1 grado.
HOUGH_THRESHOLD = 30         # Votos minimos en el acumulador.
HOUGH_MIN_LINE_LENGTH = 120  # Largo minimo del segmento detectado.
HOUGH_MAX_LINE_GAP = 150     # Brecha maxima para unir puntos colineales.

# Post-procesado simple sobre segmentos devueltos por HoughLinesP.
MAX_LINES = 2
MIN_LINE_LENGTH = 120
MIN_SLOPE = -0.30
MAX_SLOPE = 0.00
MERGE_DISTANCE_Y = 85

# Visualizacion.
RESULT_LINE_COLOR = (0, 255, 0)
RESULT_LINE_THICKNESS = 6
ROI_COLOR = (255, 160, 0)


@dataclass
class HoughSegment:
    """Segmento detectado y sus metricas para explicar el filtrado."""

    start: tuple[int, int]
    end: tuple[int, int]
    length: float
    slope: float
    y_at_center: float
    rho: float
    theta_degrees: float


# ============================================================================
# 2. ETAPAS DEL PIPELINE
# ============================================================================

def calcular_roi(width, height):
    """Convierte porcentajes de ROI en coordenadas de pixeles."""
    x0 = int(width * ROI_X_MIN)
    x1 = int(width * ROI_X_MAX)
    y0 = int(height * ROI_Y_MIN)
    y1 = int(height * ROI_Y_MAX)
    return x0, x1, y0, y1


def preprocesar_bordes(gray_roi):
    """Genera la imagen binaria que se entrega a la Transformada de Hough."""
    blurred = cv2.GaussianBlur(
        gray_roi,
        (GAUSSIAN_KERNEL_SIZE, GAUSSIAN_KERNEL_SIZE),
        GAUSSIAN_SIGMA,
    )
    edges = cv2.Canny(
        blurred,
        CANNY_THRESHOLD1,
        CANNY_THRESHOLD2,
        apertureSize=CANNY_APERTURE_SIZE,
    )
    return blurred, edges


def aplicar_hough(edges_roi):
    """Ejecuta HoughLinesP sobre la imagen de bordes."""
    return cv2.HoughLinesP(
        edges_roi,
        HOUGH_RHO,
        HOUGH_THETA,
        threshold=HOUGH_THRESHOLD,
        minLineLength=HOUGH_MIN_LINE_LENGTH,
        maxLineGap=HOUGH_MAX_LINE_GAP,
    )


def normalizar_segmento(line, x0, y0, roi_center_x):
    """Pasa un segmento local de la ROI a coordenadas globales de la imagen."""
    x1, y1, x2, y2 = map(float, line)
    x1 += x0
    x2 += x0
    y1 += y0
    y2 += y0

    if x2 < x1:
        x1, x2 = x2, x1
        y1, y2 = y2, y1

    dx = x2 - x1
    dy = y2 - y1
    if dx == 0:
        return None

    length = float(np.hypot(dx, dy))
    slope = dy / dx
    y_at_center = y1 + slope * (roi_center_x - x1)

    theta = np.arctan2(dy, dx) + np.pi / 2
    rho = x1 * np.cos(theta) + y1 * np.sin(theta)
    theta_degrees = float(np.degrees(theta) % 180)

    return HoughSegment(
        start=(int(round(x1)), int(round(y1))),
        end=(int(round(x2)), int(round(y2))),
        length=length,
        slope=slope,
        y_at_center=y_at_center,
        rho=float(rho),
        theta_degrees=theta_degrees,
    )


def filtrar_segmentos(lines, x0, y0, roi_center_x):
    """Conserva solo segmentos largos con la inclinacion esperada."""
    segmentos = []
    if lines is None:
        return segmentos

    for line in lines[:, 0, :]:
        segmento = normalizar_segmento(line, x0, y0, roi_center_x)
        if segmento is None:
            continue
        if segmento.length < MIN_LINE_LENGTH:
            continue
        if not (MIN_SLOPE <= segmento.slope <= MAX_SLOPE):
            continue
        segmentos.append(segmento)

    return segmentos


def fusionar_duplicados(segmentos):
    """Agrupa detecciones cercanas que representan la misma recta visual."""
    grupos = []

    for segmento in sorted(segmentos, key=lambda item: item.length, reverse=True):
        ya_existe = any(
            abs(segmento.y_at_center - grupo.y_at_center) < MERGE_DISTANCE_Y
            for grupo in grupos
        )
        if ya_existe:
            continue

        grupos.append(segmento)
        if len(grupos) == MAX_LINES:
            break

    return sorted(grupos, key=lambda item: item.y_at_center)


# ============================================================================
# 3. SALIDA Y REPORTE
# ============================================================================

def imprimir_reporte(total_hough, segmentos_filtrados, lineas_principales):
    print("=== REPORTE DEL EXPERIMENTO HOUGH ===")
    print(f"Resolucion rho: {HOUGH_RHO} px")
    print(f"Resolucion theta: {np.degrees(HOUGH_THETA):.1f} grado(s)")
    print(f"Umbral de votos: {HOUGH_THRESHOLD}")
    print(f"Segmentos crudos de Hough: {total_hough}")
    print(f"Segmentos tras filtro de pendiente/longitud: {len(segmentos_filtrados)}")

    if not lineas_principales:
        print("[ALERTA] Hough no encontro lineas principales con los filtros actuales.")
        return

    print(f"[EXITO] Se detectaron {len(lineas_principales)} lineas principales.")
    for index, segmento in enumerate(lineas_principales, start=1):
        print(
            f"  {index}. largo={segmento.length:.0f}px, "
            f"pendiente={segmento.slope:.3f}, "
            f"rho={segmento.rho:.1f}, theta={segmento.theta_degrees:.1f} grados"
        )


def dibujar_resultado(img_original, roi, lineas_principales):
    x0, x1, y0, y1 = roi
    img_resultados = img_original.copy()

    if MOSTRAR_RECTANGULO_ROI:
        cv2.rectangle(img_resultados, (x0, y0), (x1, y1), ROI_COLOR, 3)

    for index, segmento in enumerate(lineas_principales, start=1):
        cv2.line(
            img_resultados,
            segmento.start,
            segmento.end,
            RESULT_LINE_COLOR,
            RESULT_LINE_THICKNESS,
        )
        cv2.putText(
            img_resultados,
            str(index),
            (segmento.start[0] + 8, segmento.start[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            RESULT_LINE_COLOR,
            3,
            cv2.LINE_AA,
        )

    return img_resultados


def guardar_visualizacion(img_original, debug_edges, img_resultados):
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.title("1. Entrada original")
    plt.imshow(cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("2. Bordes Canny")
    plt.imshow(debug_edges, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("3. Hough filtrado")
    plt.imshow(cv2.cvtColor(img_resultados, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(ARCHIVO_SALIDA, dpi=300)
    plt.show()


def prototipo_hough_rectas(ruta_imagen):
    img_original = cv2.imread(ruta_imagen)
    if img_original is None:
        raise FileNotFoundError(f"No se pudo encontrar o cargar la imagen en: {ruta_imagen}")

    gray = cv2.cvtColor(img_original, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    roi = calcular_roi(width, height)
    x0, x1, y0, y1 = roi

    gray_roi = gray[y0:y1, x0:x1]
    _, edges_roi = preprocesar_bordes(gray_roi)
    lines = aplicar_hough(edges_roi)

    roi_center_x = (x0 + x1) / 2.0
    segmentos_filtrados = filtrar_segmentos(lines, x0, y0, roi_center_x)
    lineas_principales = fusionar_duplicados(segmentos_filtrados)

    total_hough = 0 if lines is None else len(lines)
    imprimir_reporte(total_hough, segmentos_filtrados, lineas_principales)

    debug_edges = np.zeros_like(gray)
    debug_edges[y0:y1, x0:x1] = edges_roi
    img_resultados = dibujar_resultado(img_original, roi, lineas_principales)
    guardar_visualizacion(img_original, debug_edges, img_resultados)


if __name__ == "__main__":
    archivo_objetivo = "Imagen sin flechas.png"
    prototipo_hough_rectas(archivo_objetivo)
