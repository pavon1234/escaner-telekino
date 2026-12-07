import streamlit as st
import cv2
import numpy as np
import pytesseract
from PIL import Image
import re
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

# Configuración de la página
st.set_page_config(page_title="Escáner Pro - YOLO Integrado", layout="centered")
st.title("🎯 Escáner Comercial (YOLOv8 + OCR)")

# 1. Cargar YOLO en memoria (Caché para que sea rápido)
@st.cache_resource(show_spinner=False)
def cargar_yolo():
    if YOLO is not None:
        # Carga el modelo nano por defecto. Aquí luego pondremos tu modelo "best.pt" entrenado.
        return YOLO('yolov8n.pt') 
    return None

modelo_yolo = cargar_yolo()

# 2. Captura de Imagen y Filtro Dinámico
foto = st.camera_input("📸 Tomar foto a los cartones (Kino/Telekino)")

input_numeros = st.text_input(
    "Ingresa o modifica tus 15 números (separados por espacios):",
    "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22"
)

def procesar_combinacion(texto):
    numeros = re.findall(r'\d+', texto)
    return set([int(n) for n in numeros if 1 <= int(n) <= 25])

combinacion_objetivo = procesar_combinacion(input_numeros)
st.markdown(f"**Buscando combinación:** `{sorted(list(combinacion_objetivo))}`")

# 3. Preprocesamiento extremo para anular colores y luces
def preprocesar_para_ocr(img_gray):
    # Ecualización para nivelar sombras
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    contraste = clahe.apply(img_gray)
    # Suavizado para matar el ruido del papel impreso
    blur = cv2.GaussianBlur(contraste, (5, 5), 0)
    # Binarización adaptativa: obliga al texto a ser negro y al cartón blanco
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 4
    )
    return thresh

def procesar_recorte(candidato):
    """Ejecuta el OCR en paralelo usando PSM 11 (Texto disperso, ideal para cajitas)."""
    x, y, w, h, roi_gray = candidato
    roi_limpia = preprocesar_para_ocr(roi_gray)
    # PSM 11 es vital para leer números separados en grillas (como el Kino)
    custom_config = r'--oem 3 --psm 11 -c tessedit_char_whitelist=0123456789'
    texto = pytesseract.image_to_string(roi_limpia, config=custom_config)
    
    numeros_encontrados = re.findall(r'\d+', texto)
    numeros_carton = set([int(n) for n in numeros_encontrados if 1 <= int(n) <= 25])
    
    if len(numeros_carton) > 3: # Filtro de validación reducido
        return {"bbox": (x, y, w, h), "numeros": numeros_carton}
    return None

@st.cache_data(show_spinner="⚡ Analizando con YOLO y OpenCV en paralelo...")
def escanear_imagen(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    
    candidatos = []
    
    # INTENTO 1: Usar YOLO para detectar bloques documentales
    usar_yolo = False
    if modelo_yolo is not None:
        resultados_yolo = modelo_yolo(img_cv, verbose=False)
        for r in resultados_yolo:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w, h = x2 - x1, y2 - y1
                if w > 50 and h > 50:
                    roi_gray = gray[y1:y1+h, x1:x1+w]
                    candidatos.append((x1, y1, w, h, roi_gray))
                    usar_yolo = True

    # INTENTO 2: Si YOLO no detectó bien el cartón, entra el motor OpenCV súper sensible
    if not usar_yolo or len(candidatos) == 0:
        blur_global = cv2.GaussianBlur(gray, (5, 5), 0)
        # Bajamos los parámetros de Canny al mínimo para detectar cualquier línea
        edged = cv2.Canny(blur_global, 10, 50)
        
        # RETR_TREE busca contornos dentro de otros contornos (cajitas amarillas)
        contornos, _ = cv2.findContours(edged, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        for c in contornos:
            # Bajamos el área mínima de 5000 a 1000 para detectar cartones lejanos o divididos
            if cv2.contourArea(c) > 1000:
                x, y, w, h = cv2.boundingRect(c)
                roi_gray = gray[y:y+h, x:x+w]
                candidatos.append((x, y, w, h, roi_gray))
                
    # Procesar todo en paralelo
    cartones_validos = []
    if candidatos:
        with ThreadPoolExecutor() as executor:
            resultados_crudos = executor.map(procesar_recorte, candidatos)
            # Evitar recuadros duplicados
            vistos = set()
            for r in resultados_crudos:
                if r is not None:
                    # Validar si el área ya fue analizada aprox
                    bbox_aprox = (r["bbox"][0]//20, r["bbox"][1]//20)
                    if bbox_aprox not in vistos:
                        cartones_validos.append(r)
                        vistos.add(bbox_aprox)
    
    # INTENTO 3 (FALLBACK): Si nada funcionó, leer la imagen completa a lo bruto
    if not cartones_validos:
        roi_limpia = preprocesar_para_ocr(gray)
        texto = pytesseract.image_to_string(roi_limpia, config=r'--oem 3 --psm 11 -c tessedit_char_whitelist=0123456789')
        nums = set([int(n) for n in re.findall(r'\d+', texto) if 1 <= int(n) <= 25])
        if len(nums) > 3:
            h_img, w_img = gray.shape
            cartones_validos.append({"bbox": (10, 10, w_img-20, h_img-20), "numeros": nums})

    return cartones_validos

# 4. Motor de Interfaz y Resultados
if foto is not None and len(combinacion_objetivo) > 0:
    image_bytes = foto.getvalue()
    cartones_detectados = escanear_imagen(image_bytes)
    
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_dibujo = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    resultados_tabla = []
    
    for idx, carton in enumerate(cartones_detectados, start=1):
        x, y, w, h = carton["bbox"]
        numeros_carton = carton["numeros"]
        
        aciertos = combinacion_objetivo.intersection(numeros_carton)
        score = len(aciertos)
        faltantes = combinacion_objetivo - aciertos
        
        if score >= 12:
            color = (0, 255, 0)
            grosor = 6
        elif score >= 8:
            color = (0, 255, 255)
            grosor = 4
        else:
            color = (0, 0, 255)
            grosor = 3
            
        cv2.rectangle(img_dibujo, (x, y), (x + w, y + h), color, grosor)
        cv2.putText(img_dibujo, f"#{idx} | Ac: {score}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
        
        resultados_tabla.append({
            "Cartón": f"#{idx}",
            "Aciertos": score,
            "Leídos": len(numeros_carton),
            "Faltan": str(sorted(list(faltantes)))
        })

    img_rgb_final = cv2.cvtColor(img_dibujo, cv2.COLOR_BGR2RGB)
    st.image(img_rgb_final, caption="Análisis Híbrido Completado", use_container_width=True)
    
    if resultados_tabla:
        df = pd.DataFrame(resultados_tabla)
        df = df.sort_values(by="Aciertos", ascending=False).reset_index(drop=True)
        st.subheader("📊 Ranking de Probabilidades")
        st.dataframe(df, use_container_width=True)
    else:
        st.error("⚠️ La imagen es demasiado borrosa o está fuera de foco. Intenta acercarte a los cartones.")
