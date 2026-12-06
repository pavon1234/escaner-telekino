import streamlit as st
import cv2
import numpy as np
import pytesseract
from PIL import Image
import re
import pandas as pd

# Configuración de la página
st.set_page_config(page_title="Escáner Telekino Pro", layout="centered")
st.title("🎯 Escáner Definitivo - Telekino")

# 1. Filtro de Confluencia (Tu Combinación)
input_numeros = st.text_input("Ingresa tus 15 números (separados por espacios):", "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15")

def procesar_combinacion(texto):
    numeros = re.findall(r'\d+', texto)
    return set([int(n) for n in numeros if 1 <= int(n) <= 25])

combinacion_objetivo = procesar_combinacion(input_numeros)
st.markdown(f"**Buscando combinación ({len(combinacion_objetivo)} números):** `{sorted(list(combinacion_objetivo))}`")

# 2. Captura de Imagen (Cámara trasera)
foto = st.camera_input("📸 Tomar foto a la pared de cartones")

def preprocesar_para_ocr(roi_gray):
    """Aplica contraste adaptativo para eliminar sombras del local y resaltar la tinta."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    contraste = clahe.apply(roi_gray)
    blur = cv2.GaussianBlur(contraste, (5,5), 0)
    # Binarización adaptativa: fondo blanco puro, letras negras
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    return thresh

def extraer_numeros(roi_procesada):
    custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789'
    texto = pytesseract.image_to_string(roi_procesada, config=custom_config)
    numeros_encontrados = re.findall(r'\d+', texto)
    return set([int(n) for n in numeros_encontrados if 1 <= int(n) <= 25])

if foto is not None and len(combinacion_objetivo) > 0:
    image = Image.open(foto)
    img_array = np.array(image)
    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    
    # Detección de contornos mejorada
    blur_global = cv2.GaussianBlur(gray, (5,5), 0)
    edged = cv2.Canny(blur_global, 30, 100)
    contornos, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    resultados = []
    id_carton = 1
    
    for c in contornos:
        area = cv2.contourArea(c)
        if area > 5000: 
            x, y, w, h = cv2.boundingRect(c)
            roi_gray = gray[y:y+h, x:x+w]
            
            roi_limpia = preprocesar_para_ocr(roi_gray)
            numeros_carton = extraer_numeros(roi_limpia)
            
            if len(numeros_carton) > 5:
                aciertos = combinacion_objetivo.intersection(numeros_carton)
                score = len(aciertos)
                faltantes = combinacion_objetivo - aciertos
                
                # Clasificación de color
                if score >= 12:
                    color = (0, 255, 0)
                    grosor = 6
                elif score >= 9:
                    color = (0, 255, 255)
                    grosor = 4
                else:
                    color = (0, 0, 255)
                    grosor = 2
                
                cv2.rectangle(img_cv, (x, y), (x + w, y + h), color, grosor)
                cv2.putText(img_cv, f"#{id_carton} | Aciertos: {score}", (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
                
                # Guardar datos para el panel de control
                resultados.append({
                    "Cartón": f"#{id_carton}",
                    "Aciertos": score,
                    "Números Detectados": len(numeros_carton),
                    "Faltan": str(sorted(list(faltantes)))
                })
                id_carton += 1

    img_rgb_final = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    st.image(img_rgb_final, caption="Análisis de pared completado.", use_column_width=True)
    
    # Mostrar Panel de Datos
    if resultados:
        df = pd.DataFrame(resultados)
        df = df.sort_values(by="Aciertos", ascending=False).reset_index(drop=True)
        st.subheader("📊 Ranking de Cartones Detectados")
        st.dataframe(df, use_container_width=True)
    else:
        st.warning("⚠️ No se detectaron cartones legibles. Intenta mejorar la iluminación o el enfoque.")
