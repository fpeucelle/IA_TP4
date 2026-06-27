"""Deteccion de un circulo con Transformada de Hough y radio conocido.

Modelo teorico:
    Un circulo puede representarse como

        (x - a)^2 + (y - b)^2 = r^2

    donde (a, b) es el centro y r es el radio. Si el radio se conoce, el problema
    se simplifica: Hough solo necesita encontrar el centro mas consistente con
    los bordes de la imagen para ese radio aproximado.

Nota sobre la forma ovalada:
    HoughCircles modela circulos, no elipses. Si la pieza se ve ovalada por
    perspectiva, el resultado sera una aproximacion circular. 

"""

from dataclasses import dataclass

import cv2
import numpy as np
import matplotlib.pyplot as plt


# ============================================================================
# 1. CONFIGURACION DEL EXPERIMENTO
# ============================================================================

ARCHIVO_SALIDA = "analisis_hough_circulo_bloque_motor.png"
MOSTRAR_RECTANGULO_ROI = True
MOSTRAR_CANDIDATOS_SECUNDARIOS = False

# Unica ROI de trabajo.
# se busca el circulo, igual que en el prototipo de rectas.
ROI_X_MIN = 0.10
ROI_X_MAX = 0.60
ROI_Y_MIN = 0.18
ROI_Y_MAX = 0.84

# Radio conocido del circulo principal detectado previamente.
KNOWN_RADIUS = 300
RADIUS_TOLERANCE = 8

# Preprocesado para HoughCircles.
MEDIAN_BLUR_KERNEL_SIZE = 5

# Parametros de Hough para circulos.
HOUGH_DP = 1.0
HOUGH_MIN_DIST = 220
HOUGH_PARAM1 = 100       # Umbral alto interno de Canny usado por HoughCircles.
HOUGH_PARAM2 = 30        # Votos minimos del acumulador para aceptar un circulo.

# Visualizacion.
CIRCLE_COLOR = (0, 255, 0)
CIRCLE_CENTER_COLOR = (0, 0, 255)
ROI_COLOR = (255, 160, 0)
LINE_THICKNESS = 5


@dataclass
class HoughCircle:
    """Circulo detectado por HoughCircles en coordenadas globales."""

    center: tuple[int, int]
    detected_radius: int
    radius: int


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


def preprocesar_para_hough_circulos(gray_roi):
    """Reduce ruido preservando bordes circulares relevantes."""
    return cv2.medianBlur(gray_roi, MEDIAN_BLUR_KERNEL_SIZE)


def aplicar_hough_circulos(gray_roi_suavizada):
    """Ejecuta HoughCircles restringiendo el radio al valor conocido."""
    return cv2.HoughCircles(
        gray_roi_suavizada,
        cv2.HOUGH_GRADIENT,
        dp=HOUGH_DP,
        minDist=HOUGH_MIN_DIST,
        param1=HOUGH_PARAM1,
        param2=HOUGH_PARAM2,
        minRadius=KNOWN_RADIUS - RADIUS_TOLERANCE,
        maxRadius=KNOWN_RADIUS + RADIUS_TOLERANCE,
    )


def normalizar_circulos(circles, x0, y0):
    """Pasa circulos locales de la ROI a coordenadas globales."""
    if circles is None:
        return []

    circles = np.round(circles[0, :]).astype(int)
    normalizados = []
    for x, y, detected_radius in circles:
        normalizados.append(
            HoughCircle(
                center=(x + x0, y + y0),
                detected_radius=int(detected_radius),
                radius=KNOWN_RADIUS,
            )
        )

    return normalizados


def seleccionar_mejor_circulo(circulos):
    """Selecciona el candidato cuyo radio detectado queda mas cerca del conocido."""
    if not circulos:
        return None
    return min(circulos, key=lambda circle: abs(circle.detected_radius - KNOWN_RADIUS))


# ============================================================================
# 3. SALIDA Y REPORTE
# ============================================================================

def imprimir_reporte(circulos, circulo_principal, roi):
    print("=== REPORTE DEL EXPERIMENTO HOUGH CIRCULOS ===")
    print(f"dp: {HOUGH_DP}")
    print(f"minDist: {HOUGH_MIN_DIST} px")
    print(f"param1: {HOUGH_PARAM1}")
    print(f"param2: {HOUGH_PARAM2}")
    print(f"radio conocido: {KNOWN_RADIUS}px")
    print(f"tolerancia usada por Hough: +/- {RADIUS_TOLERANCE}px")
    print(f"ROI: x={roi[0]}:{roi[1]}, y={roi[2]}:{roi[3]}")
    print(f"Circulos candidatos: {len(circulos)}")

    if circulo_principal is None:
        print("[ALERTA] Hough no encontro circulos con los parametros actuales.")
        return

    cx, cy = circulo_principal.center
    print("[EXITO] Se detecto 1 circulo usando radio conocido.")
    print(
        f"  centro=({cx}, {cy}), radio_dibujado={circulo_principal.radius}px, "
        f"radio_detectado={circulo_principal.detected_radius}px"
    )


def dibujar_resultado(img_original, circulos, circulo_principal, roi):
    img_resultados = img_original.copy()
    x0, x1, y0, y1 = roi

    if MOSTRAR_RECTANGULO_ROI:
        cv2.rectangle(img_resultados, (x0, y0), (x1, y1), ROI_COLOR, 3)

    if MOSTRAR_CANDIDATOS_SECUNDARIOS:
        for circle in circulos:
            cv2.circle(img_resultados, circle.center, circle.radius, (180, 180, 180), 2)

    if circulo_principal is not None:
        cv2.circle(
            img_resultados,
            circulo_principal.center,
            circulo_principal.radius,
            CIRCLE_COLOR,
            LINE_THICKNESS,
        )
        cv2.circle(img_resultados, circulo_principal.center, 7, CIRCLE_CENTER_COLOR, -1)

    return img_resultados


def guardar_visualizacion(img_original, debug_roi, img_resultados):
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.title("1. Entrada original")
    plt.imshow(cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("2. ROI suavizada")
    plt.imshow(debug_roi, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("3. Hough con radio conocido")
    plt.imshow(cv2.cvtColor(img_resultados, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(ARCHIVO_SALIDA, dpi=300)
    plt.show()


def prototipo_hough_circulos(ruta_imagen):
    img_original = cv2.imread(ruta_imagen)
    if img_original is None:
        raise FileNotFoundError(f"No se pudo encontrar o cargar la imagen en: {ruta_imagen}")

    gray = cv2.cvtColor(img_original, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    roi = calcular_roi(width, height)
    x0, x1, y0, y1 = roi

    gray_roi = gray[y0:y1, x0:x1]
    gray_roi_suavizada = preprocesar_para_hough_circulos(gray_roi)
    circles = aplicar_hough_circulos(gray_roi_suavizada)
    circulos = normalizar_circulos(circles, x0, y0)
    circulo_principal = seleccionar_mejor_circulo(circulos)

    imprimir_reporte(circulos, circulo_principal, roi)
    img_resultados = dibujar_resultado(img_original, circulos, circulo_principal, roi)
    guardar_visualizacion(img_original, gray_roi_suavizada, img_resultados)


if __name__ == "__main__":
    archivo_objetivo = "Imagen sin flechas.png"
    prototipo_hough_circulos(archivo_objetivo)
