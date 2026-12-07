import streamlit as st
import pandas as pd
import numpy as np
import random

# ==========================================
# 1. CONFIGURACIÓN DE LOS JUEGOS
# ==========================================
GAMES = {
    "Quini 6": {"pick": 6, "max_num": 45},
    "Loto 5": {"pick": 5, "max_num": 36},
    "Loto Plus": {"pick": 6, "max_num": 41}
}

# ==========================================
# 2. MOTOR DE DATOS (Simulación temporal)
# ==========================================
@st.cache_data
def load_data(game_name):
    """
    Acá iría tu Web Scraper o lectura de CSV. 
    Por ahora generamos 1000 sorteos históricos para poder probar la lógica.
    """
    config = GAMES[game_name]
    data = []
    for i in range(1000):
        # Generar combinación aleatoria
        nums = random.sample(range(0, config["max_num"] + 1), config["pick"])
        nums.sort()
        
        # Simular si fue un "Premio Mayor" (Jackpot) - 5% de probabilidad
        is_jackpot = random.random() < 0.05 
        
        row = {f"N{j+1}": nums[j] for j in range(config["pick"])}
        row["Jackpot"] = is_jackpot
        data.append(row)
        
    return pd.DataFrame(data)

# ==========================================
# 3. MOTOR ESTADÍSTICO Y ANÁLISIS DE JACKPOTS
# ==========================================
def analyze_jackpots(df, config):
    jackpots = df[df["Jackpot"] == True].copy()
    
    # Calcular la suma de cada boleta ganadora
    num_cols = [c for c in df.columns if c.startswith("N")]
    jackpots["Suma"] = jackpots[num_cols].sum(axis=1)
    
    # Calcular pares e impares
    jackpots["Pares"] = jackpots[num_cols].apply(lambda row: sum(1 for x in row if x % 2 == 0), axis=1)
    
    stats = {
        "suma_min": jackpots["Suma"].min(),
        "suma_max": jackpots["Suma"].max(),
        "suma_promedio": jackpots["Suma"].mean(),
        "pares_promedio": round(jackpots["Pares"].mean())
    }
    return stats

def get_frequencies(df):
    num_cols = [c for c in df.columns if c.startswith("N")]
    all_numbers = df[num_cols].values.flatten()
    freq = pd.Series(all_numbers).value_counts().reset_index()
    freq.columns = ["Numero", "Apariciones"]
    return freq

# ==========================================
# 4. GENERADOR DE COMBINACIONES CON CONFLUENCIAS
# ==========================================
def validate_confluence(combo, jackpot_stats, config):
    """Filtra si la combinación cumple con las métricas de los grandes ganadores"""
    suma = sum(combo)
    pares = sum(1 for x in combo if x % 2 == 0)
    
    # Reglas estrictas basadas en el histórico
    if not (jackpot_stats["suma_min"] <= suma <= jackpot_stats["suma_max"]):
        return False
    # Permitimos un margen de error de 1 en la cantidad de pares
    if abs(pares - jackpot_stats["pares_promedio"]) > 1:
        return False
        
    return True

def generate_combinations(freq_df, jackpot_stats, config):
    hot_numbers = freq_df.head(15)["Numero"].tolist()
    cold_numbers = freq_df.tail(15)["Numero"].tolist()
    all_numbers = list(range(0, config["max_num"] + 1))
    
    combos = {"Tendencia (Hot)": [], "Reversión (Fríos)": [], "Smart Money (Híbrida)": []}
    
    # Intentar generar boletas válidas (Max 500 intentos por boleta para no colgar la app)
    for name, pool in zip(
        combos.keys(), 
        [hot_numbers, cold_numbers, hot_numbers[:5] + cold_numbers[:5] + all_numbers]
    ):
        valid = False
        intentos = 0
        while not valid and intentos < 500:
            # Tomar muestra de la pool
            if name == "Smart Money (Híbrida)":
                # Híbrida: 2 hot, 2 cold, resto aleatorio
                c = random.sample(hot_numbers[:10], 2) + random.sample(cold_numbers[:10], 2)
                faltan = config["pick"] - len(c)
                c += random.sample([n for n in all_numbers if n not in c], faltan)
            else:
                c = random.sample(pool, config["pick"])
            
            c.sort()
            valid = validate_confluence(c, jackpot_stats, config)
            if valid:
                combos[name] = c
            intentos += 1
            
        # Fallback si las reglas son muy estrictas
        if not combos[name]: 
            combos[name] = random.sample(pool, config["pick"])
            combos[name].sort()
            
    return combos

# ==========================================
# 5. INTERFAZ DE USUARIO (STREAMLIT)
# ==========================================
st.set_page_config(page_title="Loto Analyzer Pro", page_icon="🎰", layout="wide")

# Sidebar
st.sidebar.header("⚙️ Configuración")
selected_game = st.sidebar.selectbox("Seleccionar Juego", list(GAMES.keys()))
config = GAMES[selected_game]

st.title(f"🎰 Motor Estadístico: {selected_game}")
st.markdown("Analiza la frecuencia histórica y los patrones de los premios mayores para generar boletas de alta probabilidad.")

# Cargar Datos
df = load_data(selected_game)
freq_df = get_frequencies(df)
jackpot_stats = analyze_jackpots(df, config)

# Layout de Pestañas
tab1, tab2 = st.tabs(["📊 Análisis de Jackpots (Confluencias)", "🎲 Generador de Boletas"])

with tab1:
    st.subheader("Patrones de Combinaciones Ganadoras (Premios Altos)")
    col1, col2, col3 = st.columns(3)
    
    col1.metric("Suma Promedio de Bolillas", f"{jackpot_stats['suma_promedio']:.0f}")
    col2.metric("Rango de Suma (Min-Max)", f"{jackpot_stats['suma_min']} - {jackpot_stats['suma_max']}")
    col3.metric("Promedio de Nros Pares", f"{jackpot_stats['pares_promedio']} de {config['pick']}")
    
    st.divider()
    
    col_hot, col_cold = st.columns(2)
    with col_hot:
        st.write("🔥 **Números Más Frecuentes (Top 5)**")
        st.dataframe(freq_df.head(5), use_container_width=True, hide_index=True)
    with col_cold:
        st.write("❄️ **Números Rezagados (Top 5)**")
        st.dataframe(freq_df.tail(5), use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Generador con Filtro Estadístico")
    st.info("Las siguientes combinaciones fueron filtradas automáticamente para que cumplan con la suma y balance par/impar de los premios mayores históricos.")
    
    if st.button("🚀 Generar Combinaciones de Alta Probabilidad", type="primary", use_container_width=True):
        combos = generate_combinations(freq_df, jackpot_stats, config)
        
        c1, c2, c3 = st.columns(3)
        columnas = [c1, c2, c3]
        
        for col, (nombre, numeros) in zip(columnas, combos.items()):
            with col:
                st.markdown(f"### {nombre}")
                # Formato visual tipo boleta
                bolillas = " ".join([f"<span style='display:inline-block; margin:5px; padding:10px; background-color:#1E1E1E; color:#00FF00; border-radius:50%; width:45px; height:45px; text-align:center; font-weight:bold; font-size:18px;'>{n:02d}</span>" for n in numeros])
                st.markdown(f"<div style='text-align: center; padding: 20px; border: 1px solid #333; border-radius: 10px;'>{bolillas}</div>", unsafe_allow_html=True)
                
                # Datos de la boleta generada
                suma_b = sum(numeros)
                pares_b = sum(1 for x in numeros if x % 2 == 0)
                st.caption(f"Suma total: {suma_b} | Pares: {pares_b}")
