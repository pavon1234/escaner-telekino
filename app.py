import streamlit as st
import cv2
import numpy as np
import pytesseract
from PIL import Image
import re

# Configuración de la página
st.set_page_config(page_title="Escáner Telekino", layout="centered")

st.title("🎯 Escáner de Alta Precisión")
st.markdown("Ingresa tu combinación y saca una foto de la pared de cartones.")

# Input de la combinación
input_numeros = st.text_input("Ingresa tus 15 números (separados por espacios):", "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15")

def procesar_combinacion(texto):
    numeros = re.findall(r'\d+', texto)
    return set([int(n) for n in numeros if 1 <= int(n) <= 25])

combinacion_objetivo = procesar_combinacion(input_numeros)
st.write(f"**Buscando estos {len(combinacion_objetivo)} números:**", sorted(list(combinacion_objetivo)))

# Captura desde la cámara del celular
foto = st.camera_input("📸 Tomar foto a los cartones")

def extraer_numeros_de_imagen(roi_img):
    custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789'
    texto = pytesseract.image_to_string(roi_img, config=custom_config)
    numeros_encontrados = re.findall(r'\d+', texto)
    return set([int(n) for n in numeros_encontrados if 1 <= int(n) <= 25])

if foto is not None and len(combinacion_objetivo) > 0:
    image = Image.open(foto)
    img_array = np.array(image)
    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edged = cv2.Canny(blur, 50, 150)
    
    contornos, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    cartones_detectados = 0
    mejor_score = 0
    
    for c in contornos:
        area = cv2.contourArea(c)
        if area > 5000: # Solo analiza bloques grandes de la foto
            x, y, w, h = cv2.boundingRect(c)
            roi = gray[y:y+h, x:x+w]
            
            numeros_carton = extraer_numeros_de_imagen(roi)
            
            if len(numeros_carton) > 5:
                cartones_detectados += 1
                aciertos = combinacion_objetivo.intersection(numeros_carton)
                score = len(aciertos)
                
                # Marcar colores según los aciertos
                if score >= 12:
                    color = (0, 255, 0) # Verde intenso
                    grosor = 6
                elif score >= 9:
                    color = (0, 255, 255) # Amarillo
                    grosor = 4
                else:
                    color = (0, 0, 255) # Rojo oscuro
                    grosor = 2
                
                if score > mejor_score:
                    mejor_score = score
                
                # Dibujar los recuadros
                cv2.rectangle(img_cv, (x, y), (x + w, y + h), color, grosor)
                cv2.putText(img_cv, f"Aciertos: {score}", (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    img_rgb_final = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    st.image(img_rgb_final, caption=f"Mejor cartón detectado: {mejor_score} aciertos.", use_column_width=True)
    
    if cartones_detectados == 0:
        st.warning("⚠️ No se leyeron bien los números. Intenta acercarte más o enfocar mejor.")
    else:
        st.success(f"✅ Se escanearon {cartones_detectados} recuadros con éxito.")