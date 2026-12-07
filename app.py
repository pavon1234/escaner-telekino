import streamlit as st
import cv2
import numpy as np
import pytesseract
from PIL import Image
import re
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

# Configuración de la página
st.set_page_config(page_title="Escáner Telekino Pro", layout="centered")
st.title("🎯 Escáner Definitivo - Telekino")

# 1. Captura de Imagen (Cámara trasera)
foto = st.camera_input("📸 Tomar foto a la pared de cartones")

# 2. Filtro Dinámico (Tu Combinación - actualiza en vivo sin re-escanear)
input_numeros = st.text_input(
    "Ingresa o modifica tus 15 números (separados por espacios):",
    "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15"
)

def procesar_combinacion(texto):
    numeros = re.findall(r'\d+', texto)
    return set([int(n) for n in numeros if 1 <= int(n) <= 25])

combinacion_objetivo = procesar_combinacion(input_numeros)
st.markdown(f"**Buscando combinación ({len(combinacion_objetivo)} números):** `{sorted(list(combinacion_objetivo))}`")

def preprocesar_para_ocr(roi_gray):
    """Aplica contraste adaptativo para eliminar sombras y resaltar los números."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contraste = clahe.apply(roi_gray)
    blur = cv2.GaussianBlur(contraste, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    return thresh

def procesar_un_carton(candidato):
    """Función ejecutada en paralelo para cada recorte detectado."""
    x, y, w, h, roi_gray = candidato
    roi_limpia = preprocesar_para_ocr(roi_gray)
    custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789'
    texto = pytesseract.image_to_string(roi_limpia, config=custom_config)
    numeros_encontrados = re.findall(r'\d+', texto)
    numeros_carton = set([int(n) for n in numeros_encontrados if 1 <= int(n) <= 25])
    
    if len(numeros_carton) > 5:
        return {"bbox": (x, y, w, h), "numeros": numeros_carton}
    return None

@st.cache_data(show_spinner="⚡ Escaneando todos los cartones en paralelo...")
def escanear_imagen_en_paralelo(image_bytes):
    """Detecta los recuadros y ejecuta el OCR simultáneamente. Guarda el resultado en caché."""
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    
    blur_global = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blur_global, 30, 100)
    contornos, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    candidatos = []
    for c in contornos:
        if cv2.contourArea(c) > 5000:
            x, y, w, h = cv2.boundingRect(c)
            roi_gray = gray[y:y+h, x:x+w]
            candidatos.append((x, y, w, h, roi_gray))
            
    # Ejecución paralela en múltiples hilos
    cartones_validos = []
    if candidatos:
        with ThreadPoolExecutor() as executor:
            resultados_crudos = executor.map(procesar_un_carton, candidatos)
            cartones_validos = [r for r in resultados_crudos if r is not None]
            
    return cartones_validos

# 3. Evaluación Dinámica y Renderizado Visual
if foto is not None and len(combinacion_objetivo) > 0:
    image_bytes = foto.getvalue()
    cartones_detectados = escanear_imagen_en_paralelo(image_bytes)
    
    # Reconstruir imagen base limpia para dibujar los colores según la combinación actual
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
            color = (0, 255, 0)     # Verde
            grosor = 6
        elif score >= 9:
            color = (0, 255, 255)   # Amarillo
            grosor = 4
        else:
            color = (0, 0, 255)     # Rojo
            grosor = 2
            
        cv2.rectangle(img_dibujo, (x, y), (x + w, y + h), color, grosor)
        cv2.putText(
            img_dibujo, f"#{idx} | Aciertos: {score}", (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3
        )
        
        resultados_tabla.append({
            "Cartón": f"#{idx}",
            "Aciertos": score,
            "Leídos": len(numeros_carton),
            "Faltan": str(sorted(list(faltantes)))
        })

    img_rgb_final = cv2.cvtColor(img_dibujo, cv2.COLOR_BGR2RGB)
    st.image(img_rgb_final, caption="Análisis completado. Edita tus números arriba para recalcular al instante.", use_container_width=True)
    
    if resultados_tabla:
        df = pd.DataFrame(resultados_tabla)
        df = df.sort_values(by="Aciertos", ascending=False).reset_index(drop=True)
        st.subheader("📊 Ranking de Cartones Detectados")
        st.dataframe(df, use_container_width=True)
    else:
        st.warning("⚠️ No se detectaron cartones legibles. Intenta acercarte más o mejorar el enfoque.")
