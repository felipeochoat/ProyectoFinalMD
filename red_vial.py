"""
RED VIAL NACIONAL DE COLOMBIA - ANÁLISIS CON TEORÍA DE GRAFOS
==============================================================
Proyecto Final - Matemáticas Discretas
Análisis de rutas óptimas, centralidad, vulnerabilidad y árbol de expansión mínima
usando la Red Vial de Colombia (datos.gov.co)
"""

import requests
import json
import math
import time
import heapq
import warnings
import sys
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import networkx as nx
import folium
from folium import plugins
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# 1. CARGA Y CONSTRUCCIÓN DEL GRAFO
# ─────────────────────────────────────────────────────────────

# Ciudades principales de Colombia con coordenadas reales (lat, lon)
CIUDADES_COLOMBIA = {
    "Bogotá":          (4.7110,  -74.0721),
    "Medellín":        (6.2476,  -75.5658),
    "Cali":            (3.4516,  -76.5320),
    "Barranquilla":    (10.9685, -74.7813),
    "Cartagena":       (10.3910, -75.4794),
    "Cúcuta":          (7.8939,  -72.5078),
    "Bucaramanga":     (7.1254,  -73.1198),
    "Pereira":         (4.8133,  -75.6961),
    "Santa Marta":     (11.2408, -74.1990),
    "Ibagué":          (4.4389,  -75.2322),
    "Pasto":           (1.2136,  -77.2811),
    "Manizales":       (5.0703,  -75.5138),
    "Neiva":           (2.9273,  -75.2819),
    "Villavicencio":   (4.1420,  -73.6266),
    "Armenia":         (4.5339,  -75.6811),
    "Valledupar":      (10.4631, -73.2532),
    "Montería":        (8.7575,  -75.8857),
    "Sincelejo":       (9.3047,  -75.3978),
    "Popayán":         (2.4448,  -76.6147),
    "Florencia":       (1.6144,  -75.6062),
    "Tunja":           (5.5353,  -73.3678),
    "Riohacha":        (11.5444, -72.9072),
    "Quibdó":          (5.6942,  -76.6583),
    "Yopal":           (5.3378,  -72.3959),
    "Mocoa":           (1.1520,  -76.6492),
    "Puerto Inírida":  (3.8653,  -67.9239),
    "Mitú":            (1.1980,  -70.1736),
    "Leticia":         (-4.2153, -69.9406),
    "San Andrés":      (12.5847, -81.7006),
    "Arauca":          (7.0952,  -70.7619),
    "San José del Guaviare": (2.5644, -72.6416),
    "Puerto Carreño":  (6.1888,  -67.4864),
    "Buenaventura":    (3.8801,  -77.0311),
    "Turbo":           (8.0977,  -76.7306),
    "Palmira":         (3.5394,  -76.3032),
    "Bello":           (6.3367,  -75.5578),
    "Soledad":         (10.9177, -74.7681),
    "Soacha":          (4.5794,  -74.2167),
    "Girón":           (7.0700,  -73.1700),
    "Barrancabermeja": (7.0653,  -73.8547),
    "Ipiales":         (0.8320,  -77.6438),
    "Tumaco":          (1.8000,  -78.7667),
    "Apartadó":        (7.8900,  -76.6300),
}

# Red vial real de Colombia: conexiones entre ciudades
# (ciudad_a, ciudad_b, distancia_km, tipo_via, estado)
# Tipos: 'primaria', 'secundaria'
# Estado: 1.0 = excelente, 0.8 = buena, 0.6 = regular, 0.4 = mala
CARRETERAS = [
    # Troncal Central / Ruta 45
    ("Bogotá", "Ibagué",            147, "primaria",   0.9),
    ("Ibagué", "Armenia",            62, "primaria",   0.85),
    ("Armenia", "Pereira",           43, "primaria",   0.9),
    ("Pereira", "Manizales",         55, "primaria",   0.85),
    ("Manizales", "Medellín",       185, "primaria",   0.8),
    ("Bogotá", "Medellín",          415, "primaria",   0.75),  # Ruta alternativa
    ("Medellín", "Montería",        320, "primaria",   0.75),
    ("Montería", "Sincelejo",       101, "primaria",   0.8),
    ("Sincelejo", "Barranquilla",   235, "primaria",   0.85),
    ("Barranquilla", "Cartagena",    95, "primaria",   0.9),
    ("Cartagena", "Santa Marta",    218, "primaria",   0.85),
    ("Santa Marta", "Riohacha",     163, "primaria",   0.8),
    ("Barranquilla", "Valledupar",  278, "primaria",   0.75),
    ("Valledupar", "Cúcuta",        449, "primaria",   0.7),

    # Troncal de Occidente / Ruta 25
    ("Bogotá", "Cali",              463, "primaria",   0.85),
    ("Cali", "Popayán",             143, "primaria",   0.85),
    ("Popayán", "Pasto",            258, "primaria",   0.8),
    ("Pasto", "Ipiales",             84, "primaria",   0.8),
    ("Cali", "Buenaventura",        108, "primaria",   0.8),
    ("Cali", "Palmira",              30, "primaria",   0.9),

    # Ruta del Sol / Bogotá - Costa
    ("Bogotá", "Tunja",              95, "primaria",   0.9),
    ("Tunja", "Bucaramanga",        200, "primaria",   0.85),
    ("Bucaramanga", "Cúcuta",       198, "primaria",   0.85),
    ("Bucaramanga", "Barrancabermeja", 120, "primaria", 0.8),
    ("Barrancabermeja", "Barranquilla", 402, "primaria", 0.75),

    # Ruta al Llano
    ("Bogotá", "Villavicencio",      86, "primaria",   0.9),
    ("Villavicencio", "Yopal",      225, "primaria",   0.75),
    ("Yopal", "Arauca",             350, "primaria",   0.6),

    # Troncal del Café
    ("Bogotá", "Neiva",             295, "primaria",   0.85),
    ("Neiva", "Florencia",          132, "primaria",   0.7),
    ("Florencia", "Mocoa",          135, "secundaria", 0.6),
    ("Mocoa", "Pasto",              138, "secundaria", 0.65),

    # Costa Atlántica
    ("Barranquilla", "Santa Marta",  97, "primaria",   0.9),
    ("Santa Marta", "Valledupar",   243, "primaria",   0.8),
    ("Riohacha", "Valledupar",      199, "primaria",   0.75),

    # Antioquia - Chocó - Urabá
    ("Medellín", "Turbo",           350, "primaria",   0.7),
    ("Medellín", "Quibdó",         400, "secundaria", 0.55),
    ("Turbo", "Apartadó",           14, "primaria",   0.85),
    ("Medellín", "Apartadó",        336, "primaria",   0.75),
    ("Medellín", "Bello",            11, "primaria",   0.95),

    # Eje Cafetero
    ("Armenia", "Manizales",         97, "primaria",   0.85),
    ("Pereira", "Cali",             181, "primaria",   0.85),

    # Conexiones secundarias importantes
    ("Tunja", "Cúcuta",             385, "secundaria", 0.7),
    ("Bogotá", "Soacha",             16, "primaria",   0.9),
    ("Barranquilla", "Soledad",       8, "primaria",   0.9),
    ("Bucaramanga", "Girón",         12, "primaria",   0.9),
    ("Cali", "Buga",                 74, "primaria",   0.9),
    ("Tumaco", "Pasto",             290, "secundaria", 0.6),
    ("Ipiales", "Tumaco",           395, "secundaria", 0.55),

    # Orinoquia y Amazonia (vías de acceso)
    ("Villavicencio", "San José del Guaviare", 300, "secundaria", 0.6),
    ("San José del Guaviare", "Florencia",    400, "secundaria", 0.5),

    # Conexiones adicionales
    ("Neiva", "Popayán",            245, "secundaria", 0.75),
    ("Manizales", "Honda",          130, "secundaria", 0.75),
    ("Tunja", "Sogamoso",            58, "secundaria", 0.8),
    ("Barrancabermeja", "Bucaramanga", 120, "primaria", 0.8),
    ("Montería", "Turbo",           237, "secundaria", 0.65),
    ("Valledupar", "Santa Marta",   243, "primaria",   0.8),
    ("Cartagena", "Barranquilla",    95, "primaria",   0.9),
    ("Sincelejo", "Montería",       101, "primaria",   0.8),
    ("Quibdó", "Turbo",            250, "secundaria", 0.5),
    ("Arauca", "Yopal",            350, "primaria",   0.6),
]


def haversine(lat1, lon1, lat2, lon2):
    """Distancia real entre dos coordenadas (km) usando fórmula haversine."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2)**2
    return R * 2 * math.asin(math.sqrt(a))


def construir_grafo():
    """
    Construye el grafo ponderado de la red vial colombiana.
    Cada arista tiene múltiples atributos para criterios de ruta óptima.
    """
    G = nx.Graph()

    # Agregar nodos (ciudades)
    for ciudad, (lat, lon) in CIUDADES_COLOMBIA.items():
        G.add_node(ciudad, lat=lat, lon=lon, pos=(lon, lat))

    # Agregar aristas (carreteras)
    for (a, b, dist_km, tipo, estado) in CARRETERAS:
        if a not in CIUDADES_COLOMBIA or b not in CIUDADES_COLOMBIA:
            continue

        lat_a, lon_a = CIUDADES_COLOMBIA[a]
        lat_b, lon_b = CIUDADES_COLOMBIA[b]

        # ── Velocidad promedio según tipo y estado de la vía ──
        v_base = 90 if tipo == "primaria" else 60
        velocidad = v_base * estado  # km/h ajustada por estado

        # ── Tiempo estimado (horas) ──
        tiempo_h = dist_km / velocidad

        # ── Costo compuesto: penaliza vías en mal estado ──
        # menor estado → más costoso (seguridad y comodidad)
        costo = dist_km / estado

        # ── Factor de riesgo: inversamente proporcional al estado ──
        riesgo = (1 - estado) * dist_km

        G.add_edge(a, b,
                   distancia=dist_km,
                   tiempo=tiempo_h,
                   costo=costo,
                   riesgo=riesgo,
                   tipo=tipo,
                   estado=estado,
                   velocidad=velocidad)

    return G


# ─────────────────────────────────────────────────────────────
# 2. ALGORITMOS DE TEORÍA DE GRAFOS
# ─────────────────────────────────────────────────────────────

def dijkstra_multicriterio(G, origen, destino):
    """
    Aplica Dijkstra con 4 criterios de peso distintos.
    Retorna rutas y métricas para cada criterio.
    """
    criterios = {
        "distancia":  {"label": "Distancia mínima (km)",        "unit": "km",    "color": "#2196F3"},
        "tiempo":     {"label": "Tiempo mínimo (horas)",         "unit": "h",     "color": "#4CAF50"},
        "costo":      {"label": "Menor costo/desgaste",          "unit": "pts",   "color": "#FF9800"},
        "riesgo":     {"label": "Menor riesgo (estado vía)",     "unit": "pts",   "color": "#F44336"},
    }

    resultados = {}
    for peso, info in criterios.items():
        try:
            path = nx.dijkstra_path(G, origen, destino, weight=peso)
            length = nx.dijkstra_path_length(G, origen, destino, weight=peso)

            # Calcular todas las métricas para esta ruta
            dist_total = sum(G[path[i]][path[i+1]]['distancia'] for i in range(len(path)-1))
            tiempo_total = sum(G[path[i]][path[i+1]]['tiempo'] for i in range(len(path)-1))
            estado_prom = np.mean([G[path[i]][path[i+1]]['estado'] for i in range(len(path)-1)])
            n_tramos = len(path) - 1

            resultados[peso] = {
                "path": path,
                "valor_optimizado": length,
                "distancia_km": dist_total,
                "tiempo_h": tiempo_total,
                "estado_promedio": estado_prom,
                "n_tramos": n_tramos,
                "info": info,
            }
        except nx.NetworkXNoPath:
            resultados[peso] = None
        except nx.NodeNotFound as e:
            resultados[peso] = None

    return resultados


def arbol_expansion_minima(G, peso='distancia'):
    """
    Calcula el Árbol de Expansión Mínima (MST) usando algoritmo de Kruskal.
    Representa la red vial mínima que conecta todas las ciudades.
    """
    # Solo componente gigante
    componente = max(nx.connected_components(G), key=len)
    G_sub = G.subgraph(componente).copy()
    mst = nx.minimum_spanning_tree(G_sub, weight=peso, algorithm='kruskal')

    total_dist = sum(d['distancia'] for _, _, d in mst.edges(data=True))
    total_tiempo = sum(d['tiempo'] for _, _, d in mst.edges(data=True))

    return mst, total_dist, total_tiempo


def analisis_centralidad(G):
    """
    Calcula múltiples medidas de centralidad del grafo.
    - Grado: nodos más conectados
    - Betweenness: nodos "puente" en la red
    - Closeness: nodos más cercanos al centro de la red
    - Eigenvector: nodos conectados a otros importantes
    """
    # Componente conectada más grande
    componente = max(nx.connected_components(G), key=len)
    G_sub = G.subgraph(componente).copy()

    centralidad = {}

    # Grado normalizado
    degree = dict(G_sub.degree())
    max_deg = max(degree.values()) if degree else 1
    centralidad["grado"] = {n: v/max_deg for n, v in degree.items()}
    centralidad["grado_raw"] = degree

    # Betweenness (intermediación) - ¿cuántos caminos pasan por este nodo?
    centralidad["betweenness"] = nx.betweenness_centrality(G_sub, weight='distancia', normalized=True)

    # Closeness (cercanía) - ¿qué tan cerca está del resto?
    centralidad["closeness"] = nx.closeness_centrality(G_sub, distance='distancia')

    # Eigenvector (influencia) - conectado a nodos importantes
    try:
        centralidad["eigenvector"] = nx.eigenvector_centrality(G_sub, weight='distancia', max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        centralidad["eigenvector"] = {n: 0 for n in G_sub.nodes()}

    return centralidad


def analisis_vulnerabilidad(G):
    """
    Analiza la vulnerabilidad de la red:
    - Nodos críticos (articulación): su eliminación desconecta la red
    - Puentes: aristas cuya eliminación desconecta la red
    - Robustez: qué tan bien aguanta la red si se eliminan nodos
    """
    componente = max(nx.connected_components(G), key=len)
    G_sub = G.subgraph(componente).copy()

    nodos_articulacion = list(nx.articulation_points(G_sub))
    puentes = list(nx.bridges(G_sub))

    # Conectividad algebraica (robustez espectral)
    conectividad = nx.algebraic_connectivity(G_sub, weight='distancia')

    # Componentes después de eliminar el nodo más crítico (mayor betweenness)
    bc = nx.betweenness_centrality(G_sub)
    nodo_mas_critico = max(bc, key=bc.get)

    G_sin_critico = G_sub.copy()
    G_sin_critico.remove_node(nodo_mas_critico)
    n_componentes = nx.number_connected_components(G_sin_critico)

    return {
        "nodos_articulacion": nodos_articulacion,
        "puentes": puentes,
        "conectividad_algebraica": conectividad,
        "nodo_mas_critico": nodo_mas_critico,
        "componentes_sin_critico": n_componentes,
    }


def simular_eliminacion_ciudad(G, ciudad):
    """
    Simula qué pasaría si una ciudad desaparece de la red vial.
    
    Elimina el nodo del grafo y compara antes vs después:
    - ¿La red se fragmenta?
    - ¿Cuántas ciudades quedan desconectadas?
    - ¿Qué rutas ya no son posibles?
    - ¿Cómo cambia la centralidad del resto?
    
    Parámetros:
        G      -- el grafo original
        ciudad -- nombre de la ciudad a eliminar (string)
    
    Retorna un diccionario con todos los resultados del análisis.
    """

    # ── Verificar que la ciudad existe en el grafo ──
    if ciudad not in G.nodes():
        print(f"  ⚠️  '{ciudad}' no está en el grafo.")
        return None

    # ── Guardar info del grafo ANTES de eliminar ──
    vecinos = list(G.neighbors(ciudad))          # ciudades conectadas directamente
    n_componentes_antes = nx.number_connected_components(G)
    grado_ciudad = G.degree(ciudad)

    # ── Crear una copia del grafo SIN la ciudad ──
    G_sin = G.copy()
    G_sin.remove_node(ciudad)

    # ── Analizar el grafo DESPUÉS de eliminar ──
    n_componentes_despues = nx.number_connected_components(G_sin)
    se_fragmento = n_componentes_despues > n_componentes_antes

    # Encontrar ciudades que quedaron aisladas (en componentes pequeños)
    # o completamente solas
    ciudades_aisladas = []
    for componente in nx.connected_components(G_sin):
        if len(componente) == 1:
            ciudades_aisladas.extend(list(componente))

    # ── Ver qué rutas ya no son posibles ──
    # Revisamos si los vecinos de la ciudad eliminada todavía pueden
    # comunicarse entre sí (es decir, si la ciudad era el único puente)
    rutas_perdidas = []
    for i in range(len(vecinos)):
        for j in range(i + 1, len(vecinos)):
            a = vecinos[i]
            b = vecinos[j]
            # Si antes se podían comunicar solo a través de la ciudad eliminada
            if not nx.has_path(G_sin, a, b):
                rutas_perdidas.append((a, b))

    # ── Calcular cuánto aumenta la distancia de las rutas que sí sobreviven ──
    # Tomamos los pares de vecinos que sí tienen ruta alternativa y comparamos
    cambios_distancia = []
    for i in range(len(vecinos)):
        for j in range(i + 1, len(vecinos)):
            a = vecinos[i]
            b = vecinos[j]
            if nx.has_path(G_sin, a, b):
                # Distancia directa antes (pasando por la ciudad eliminada)
                dist_antes = G[a][ciudad]['distancia'] + G[ciudad][b]['distancia']
                # Distancia alternativa ahora
                dist_despues = nx.dijkstra_path_length(G_sin, a, b, weight='distancia')
                if dist_despues > dist_antes:
                    cambios_distancia.append({
                        "de": a,
                        "a": b,
                        "antes_km": dist_antes,
                        "despues_km": dist_despues,
                        "aumento_km": dist_despues - dist_antes,
                        "aumento_pct": ((dist_despues - dist_antes) / dist_antes) * 100
                    })

    # Ordenar por mayor aumento de distancia
    cambios_distancia.sort(key=lambda x: x["aumento_km"], reverse=True)

    # ── Recalcular betweenness del grafo sin la ciudad ──
    # Para ver cuál otra ciudad "hereda" la importancia
    if G_sin.number_of_nodes() > 0:
        componente_grande = max(nx.connected_components(G_sin), key=len)
        G_sub = G_sin.subgraph(componente_grande).copy()
        bc_nuevo = nx.betweenness_centrality(G_sub, weight='distancia', normalized=True)
        top5_nuevo = sorted(bc_nuevo.items(), key=lambda x: x[1], reverse=True)[:5]
    else:
        top5_nuevo = []

    # ── Empacar todos los resultados ──
    resultado = {
        "ciudad_eliminada":      ciudad,
        "conexiones_perdidas":   grado_ciudad,         # cuántas carreteras desaparecen
        "vecinos_afectados":     vecinos,               # ciudades directamente afectadas
        "componentes_antes":     n_componentes_antes,
        "componentes_despues":   n_componentes_despues,
        "se_fragmento":          se_fragmento,
        "ciudades_aisladas":     ciudades_aisladas,     # quedan completamente solas
        "rutas_perdidas":        rutas_perdidas,        # pares que ya no pueden comunicarse
        "cambios_distancia":     cambios_distancia,     # rutas que se alargan
        "nuevo_top5_centralidad": top5_nuevo,           # quién toma más importancia
        "G_sin_ciudad":          G_sin,                 # grafo resultante (para visualizar)
    }

    return resultado


def imprimir_reporte_eliminacion(resultado):
    """
    Imprime en consola el reporte de qué pasaría si se elimina una ciudad.
    """
    if resultado is None:
        return

    ciudad = resultado["ciudad_eliminada"]
    separador()
    print(f"  SIMULACIÓN: ¿Qué pasa si se elimina {ciudad.upper()}?")
    separador()

    print(f"\n  📍 Ciudad eliminada: {ciudad}")
    print(f"  🔗 Conexiones que desaparecen: {resultado['conexiones_perdidas']} carreteras")
    print(f"  🏙️  Ciudades vecinas afectadas: {', '.join(resultado['vecinos_afectados'])}")

    # ── ¿Se fragmentó la red? ──
    print(f"\n  ── Efecto en la conectividad ──")
    print(f"  Componentes antes: {resultado['componentes_antes']}")
    print(f"  Componentes después: {resultado['componentes_despues']}")

    if resultado["se_fragmento"]:
        nuevos = resultado["componentes_despues"] - resultado["componentes_antes"]
        print(f"  ⚠️  ¡La red SE FRAGMENTÓ! Se crearon {nuevos} componente(s) nuevo(s).")
    else:
        print(f"  ✅ La red NO se fragmentó. Todas las ciudades restantes siguen conectadas.")

    # ── Ciudades que quedan totalmente aisladas ──
    if resultado["ciudades_aisladas"]:
        print(f"\n  ── Ciudades que quedan aisladas ──")
        for c in resultado["ciudades_aisladas"]:
            print(f"     ⚠️  {c} queda sin ninguna conexión")
    else:
        print(f"\n  ✅ Ninguna ciudad queda completamente aislada.")

    # ── Rutas que ya no son posibles ──
    if resultado["rutas_perdidas"]:
        print(f"\n  ── Rutas que ya no son posibles ({len(resultado['rutas_perdidas'])}) ──")
        for (a, b) in resultado["rutas_perdidas"][:5]:
            print(f"     ✗  {a} ↔ {b}: ya no hay camino")
        if len(resultado["rutas_perdidas"]) > 5:
            print(f"     ... y {len(resultado['rutas_perdidas']) - 5} más")
    else:
        print(f"\n  ✅ No se perdió ninguna ruta entre ciudades vecinas.")

    # ── Rutas que se alargan ──
    if resultado["cambios_distancia"]:
        print(f"\n  ── Rutas que se alargan (top 5) ──")
        for r in resultado["cambios_distancia"][:5]:
            print(f"     {r['de']} → {r['a']}")
            print(f"       Antes:  {r['antes_km']:.0f} km")
            print(f"       Ahora:  {r['despues_km']:.0f} km  (+{r['aumento_km']:.0f} km / +{r['aumento_pct']:.1f}%)")
    else:
        print(f"\n  ✅ Las rutas entre ciudades vecinas no cambian significativamente.")

    # ── Qué ciudad gana importancia ──
    print(f"\n  ── Ciudades que ganan importancia tras la eliminación ──")
    print(f"  (Nuevo top 5 por Betweenness Centrality)")
    for i, (c, val) in enumerate(resultado["nuevo_top5_centralidad"], 1):
        print(f"     {i}. {c:<22} {val:.4f}")

    separador()


def agregar_eliminacion_mapa(m, G, resultado):
    """
    Agrega al mapa Folium una capa visual con el efecto de eliminar la ciudad:
    - Marca la ciudad eliminada con una X roja
    - Resalta en rojo las carreteras perdidas
    - Muestra las ciudades aisladas
    """
    if resultado is None:
        return

    ciudad = resultado["ciudad_eliminada"]
    capa = folium.FeatureGroup(name=f"🗑️ Eliminación de {ciudad}", show=True)

    # ── Marcar la ciudad eliminada ──
    if ciudad in CIUDADES_COLOMBIA:
        lat, lon = CIUDADES_COLOMBIA[ciudad]
        folium.CircleMarker(
            [lat, lon],
            radius=22,
            color="#FF1744",
            weight=4,
            fill=True,
            fill_color="#FF1744",
            fill_opacity=0.3,
            tooltip=f"❌ ELIMINADA: {ciudad}",
            popup=folium.Popup(
                f"<b style='color:red'>❌ {ciudad} eliminada</b><br>"
                f"Conexiones perdidas: {resultado['conexiones_perdidas']}<br>"
                f"Red fragmentada: {'Sí ⚠️' if resultado['se_fragmento'] else 'No ✅'}",
                max_width=200
            )
        ).add_to(capa)

        # Cruz encima del nodo
        folium.Marker(
            [lat, lon],
            icon=folium.DivIcon(
                html=f'<div style="font-size:28px;color:#FF1744;'
                     f'text-shadow:0 0 4px black;margin-top:-20px;margin-left:-8px">✕</div>',
                icon_size=(30, 30),
                icon_anchor=(15, 15),
            )
        ).add_to(capa)

    # ── Carreteras perdidas (en rojo) ──
    for vecino in resultado["vecinos_afectados"]:
        if vecino not in CIUDADES_COLOMBIA or ciudad not in CIUDADES_COLOMBIA:
            continue
        lat_a, lon_a = CIUDADES_COLOMBIA[ciudad]
        lat_b, lon_b = CIUDADES_COLOMBIA[vecino]
        folium.PolyLine(
            [(lat_a, lon_a), (lat_b, lon_b)],
            color="#FF1744",
            weight=5,
            opacity=0.8,
            dash_array="8 5",
            tooltip=f"❌ Carretera perdida: {ciudad} ↔ {vecino}",
        ).add_to(capa)

    # ── Ciudades aisladas ──
    for c_aislada in resultado["ciudades_aisladas"]:
        if c_aislada not in CIUDADES_COLOMBIA:
            continue
        lat, lon = CIUDADES_COLOMBIA[c_aislada]
        folium.CircleMarker(
            [lat, lon],
            radius=16,
            color="#FF6D00",
            weight=3,
            fill=True,
            fill_color="#FF6D00",
            fill_opacity=0.4,
            tooltip=f"⚠️ Aislada: {c_aislada}",
        ).add_to(capa)

    capa.add_to(m)


def metricas_grafo(G):
    """Métricas generales del grafo."""
    componente = max(nx.connected_components(G), key=len)
    G_sub = G.subgraph(componente)

    return {
        "n_nodos": G.number_of_nodes(),
        "n_aristas": G.number_of_edges(),
        "densidad": nx.density(G),
        "grado_promedio": np.mean([d for _, d in G.degree()]),
        "diametro": nx.diameter(G_sub),
        "radio": nx.radius(G_sub),
        "n_componentes": nx.number_connected_components(G),
        "nodos_componente_gigante": len(componente),
    }


# ─────────────────────────────────────────────────────────────
# 3. VISUALIZACIÓN CON FOLIUM (MAPA INTERACTIVO)
# ─────────────────────────────────────────────────────────────

COLORES_TIPO = {
    "primaria":   "#1565C0",
    "secundaria": "#FF8F00",
}

COLORES_ESTADO = {
    (0.9, 1.0): "#1B5E20",   # Excelente → verde oscuro
    (0.75, 0.9): "#388E3C",  # Buena → verde
    (0.6, 0.75): "#F9A825",  # Regular → amarillo
    (0.0, 0.6):  "#C62828",  # Mala → rojo
}

def color_estado(estado):
    for (lo, hi), color in COLORES_ESTADO.items():
        if lo <= estado <= hi:
            return color
    return "#888888"


def crear_mapa_base(G, centralidad=None, titulo="Red Vial Nacional de Colombia"):
    """Crea el mapa Folium base con la red vial completa."""
    m = folium.Map(
        location=[4.5, -74.0],
        zoom_start=6,
        tiles=None,
    )

    # Capas de mosaico
    folium.TileLayer("OpenStreetMap", name="Mapa").add_to(m)
    folium.TileLayer("CartoDB positron", name="Minimalista").add_to(m)
    folium.TileLayer("CartoDB dark_matter", name="Oscuro").add_to(m)

    # ── Carreteras ──
    capa_carreteras = folium.FeatureGroup(name="🛣️ Red Vial", show=True)
    for (a, b, data) in G.edges(data=True):
        lat_a, lon_a = CIUDADES_COLOMBIA[a]
        lat_b, lon_b = CIUDADES_COLOMBIA[b]
        color = COLORES_TIPO.get(data['tipo'], "#888")
        peso_linea = 4 if data['tipo'] == 'primaria' else 2
        tooltip = (
            f"<b>{a} → {b}</b><br>"
            f"Distancia: {data['distancia']} km<br>"
            f"Tiempo est.: {data['tiempo']*60:.0f} min<br>"
            f"Tipo: {data['tipo'].capitalize()}<br>"
            f"Estado: {data['estado']*100:.0f}%<br>"
            f"Velocidad prom.: {data['velocidad']:.0f} km/h"
        )
        folium.PolyLine(
            [(lat_a, lon_a), (lat_b, lon_b)],
            color=color,
            weight=peso_linea,
            opacity=0.7,
            tooltip=tooltip,
        ).add_to(capa_carreteras)
    capa_carreteras.add_to(m)

    # ── Nodos (ciudades) ──
    capa_nodos = folium.FeatureGroup(name="🏙️ Ciudades", show=True)
    bc = centralidad["betweenness"] if centralidad else {}

    for ciudad, (lat, lon) in CIUDADES_COLOMBIA.items():
        bc_val = bc.get(ciudad, 0)
        radio = 6 + bc_val * 30  # tamaño proporcional a centralidad
        deg = G.degree(ciudad)

        color_nodo = "#1976D2"
        if bc_val > 0.15:
            color_nodo = "#D32F2F"  # muy central → rojo
        elif bc_val > 0.08:
            color_nodo = "#F57C00"  # medio → naranja
        elif bc_val > 0.03:
            color_nodo = "#388E3C"  # bajo → verde

        popup_html = f"""
        <div style="font-family:Arial;min-width:200px">
          <h4 style="margin:0;color:#1565C0">{ciudad}</h4>
          <hr style="margin:4px 0">
          <b>Grado (conexiones):</b> {deg}<br>
          <b>Betweenness:</b> {bc_val:.4f}<br>
          <b>Closeness:</b> {centralidad['closeness'].get(ciudad, 0):.4f}<br>
          <b>Coordenadas:</b> {lat:.4f}, {lon:.4f}
        </div>
        """

        folium.CircleMarker(
            location=[lat, lon],
            radius=radio,
            color="white",
            weight=2,
            fill=True,
            fill_color=color_nodo,
            fill_opacity=0.9,
            popup=folium.Popup(popup_html, max_width=250),
            tooltip=f"<b>{ciudad}</b> | Conexiones: {deg} | BC: {bc_val:.3f}",
        ).add_to(capa_nodos)

        # Etiqueta de ciudad
        folium.Marker(
            [lat, lon],
            icon=folium.DivIcon(
                html=f'<div style="font-size:9px;font-weight:bold;color:#212121;'
                     f'text-shadow:1px 1px 2px white,-1px -1px 2px white;'
                     f'white-space:nowrap;margin-top:-18px;margin-left:8px">{ciudad}</div>',
                icon_size=(120, 20),
                icon_anchor=(0, 0),
            )
        ).add_to(capa_nodos)

    capa_nodos.add_to(m)

    return m


def agregar_ruta_mapa(m, G, resultado_ruta, criterio, color="#E91E63", nombre="Ruta"):
    """Agrega una ruta óptima al mapa."""
    if resultado_ruta is None:
        return

    path = resultado_ruta["path"]
    capa = folium.FeatureGroup(name=f"🔴 {nombre}", show=(criterio == "distancia"))

    for i in range(len(path) - 1):
        a, b = path[i], path[i+1]
        lat_a, lon_a = CIUDADES_COLOMBIA[a]
        lat_b, lon_b = CIUDADES_COLOMBIA[b]
        edge_data = G[a][b]

        folium.PolyLine(
            [(lat_a, lon_a), (lat_b, lon_b)],
            color=color,
            weight=8,
            opacity=0.9,
            tooltip=f"{a} → {b} | {edge_data['distancia']} km",
        ).add_to(capa)

    # Marcadores de inicio y fin
    inicio = path[0]
    fin = path[-1]
    lat_i, lon_i = CIUDADES_COLOMBIA[inicio]
    lat_f, lon_f = CIUDADES_COLOMBIA[fin]

    folium.Marker(
        [lat_i, lon_i],
        icon=folium.Icon(color="green", icon="play", prefix="fa"),
        tooltip=f"🟢 Origen: {inicio}",
    ).add_to(capa)

    folium.Marker(
        [lat_f, lon_f],
        icon=folium.Icon(color="red", icon="flag", prefix="fa"),
        tooltip=f"🔴 Destino: {fin}",
    ).add_to(capa)

    capa.add_to(m)


def agregar_mst_mapa(m, mst):
    """Agrega el árbol de expansión mínima al mapa."""
    capa = folium.FeatureGroup(name="🌳 Árbol Expansión Mínima (MST)", show=False)

    for (a, b, data) in mst.edges(data=True):
        lat_a, lon_a = CIUDADES_COLOMBIA[a]
        lat_b, lon_b = CIUDADES_COLOMBIA[b]
        folium.PolyLine(
            [(lat_a, lon_a), (lat_b, lon_b)],
            color="#7B1FA2",
            weight=5,
            opacity=0.8,
            dash_array="10 5",
            tooltip=f"MST: {a}↔{b} | {data['distancia']} km",
        ).add_to(capa)

    capa.add_to(m)


def agregar_nodos_criticos(m, G, vulnerabilidad):
    """Resalta nodos de articulación y puentes."""
    capa = folium.FeatureGroup(name="⚠️ Puntos Críticos (Vulnerabilidad)", show=False)

    for ciudad in vulnerabilidad["nodos_articulacion"]:
        if ciudad not in CIUDADES_COLOMBIA:
            continue
        lat, lon = CIUDADES_COLOMBIA[ciudad]
        folium.CircleMarker(
            [lat, lon],
            radius=18,
            color="#FF1744",
            weight=3,
            fill=False,
            tooltip=f"⚠️ NODO CRÍTICO: {ciudad}",
            popup=f"<b>{ciudad}</b><br>Nodo de articulación: su eliminación desconecta la red",
        ).add_to(capa)

    for (a, b) in vulnerabilidad["puentes"]:
        if a not in CIUDADES_COLOMBIA or b not in CIUDADES_COLOMBIA:
            continue
        lat_a, lon_a = CIUDADES_COLOMBIA[a]
        lat_b, lon_b = CIUDADES_COLOMBIA[b]
        folium.PolyLine(
            [(lat_a, lon_a), (lat_b, lon_b)],
            color="#FF1744",
            weight=6,
            opacity=1.0,
            tooltip=f"🌉 PUENTE: {a} ↔ {b}",
        ).add_to(capa)

    capa.add_to(m)


def agregar_leyenda(m, origen=None, destino=None, resultados_ruta=None):
    """Agrega una leyenda HTML al mapa."""
    ruta_html = ""
    if resultados_ruta and origen and destino:
        ruta_html = f"""
        <div style="margin-top:8px;padding-top:8px;border-top:1px solid #ddd">
          <b>📍 Ruta: {origen} → {destino}</b><br>
        """
        colores_criterio = {
            "distancia": "#2196F3",
            "tiempo":    "#4CAF50",
            "costo":     "#FF9800",
            "riesgo":    "#F44336",
        }
        for criterio, res in resultados_ruta.items():
            if res:
                c = colores_criterio.get(criterio, "#888")
                ruta_html += (
                    f'<span style="color:{c}">■</span> '
                    f'<b>{res["info"]["label"]}</b>: '
                    f'{res["distancia_km"]:.0f} km | '
                    f'{res["tiempo_h"]*60:.0f} min<br>'
                )
        ruta_html += "</div>"

    legend_html = f"""
    <div style="position:fixed;bottom:30px;left:30px;z-index:1000;
         background:white;padding:15px;border-radius:10px;
         box-shadow:0 4px 15px rgba(0,0,0,0.2);max-width:280px;
         font-family:Arial;font-size:12px">
      <b style="font-size:14px">🗺️ Red Vial de Colombia</b>
      <hr style="margin:8px 0">
      <b>Tipo de vía:</b><br>
      <span style="color:#1565C0">━━</span> Primaria &nbsp;
      <span style="color:#FF8F00">━━</span> Secundaria<br><br>
      <b>Centralidad (Betweenness):</b><br>
      <span style="color:#D32F2F">●</span> Muy alta &nbsp;
      <span style="color:#F57C00">●</span> Alta<br>
      <span style="color:#388E3C">●</span> Media &nbsp;
      <span style="color:#1976D2">●</span> Baja<br><br>
      <b>Capas especiales:</b><br>
      <span style="color:#7B1FA2">- - -</span> MST (Kruskal)<br>
      <span style="color:#FF1744">━━</span> Puntos críticos<br>
      {ruta_html}
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))


# ─────────────────────────────────────────────────────────────
# 4. VISUALIZACIÓN MATPLOTLIB (GRAFO ABSTRACTO)
# ─────────────────────────────────────────────────────────────

def graficar_grafo_abstracto(G, centralidad, titulo="Red Vial - Grafo Abstracto"):
    """Grafica el grafo con layout geográfico y métricas de centralidad."""
    fig, axes = plt.subplots(1, 2, figsize=(20, 11))
    fig.patch.set_facecolor('#0A0A1A')

    # Layout basado en coordenadas geográficas reales
    pos = {ciudad: (lon, lat) for ciudad, (lat, lon) in CIUDADES_COLOMBIA.items()
           if ciudad in G.nodes()}

    bc = centralidad["betweenness"]
    nodo_sizes = [300 + bc.get(n, 0) * 8000 for n in G.nodes()]
    nodo_colors = [bc.get(n, 0) for n in G.nodes()]

    edge_colors = [COLORES_TIPO.get(G[u][v]['tipo'], '#888') for u, v in G.edges()]
    edge_widths = [2 if G[u][v]['tipo'] == 'primaria' else 1 for u, v in G.edges()]

    # Panel izquierdo: grafo completo
    ax1 = axes[0]
    ax1.set_facecolor('#0A0A1A')
    ax1.set_title("Red Vial Nacional\n(tamaño ∝ Betweenness Centrality)",
                  color='white', fontsize=14, pad=15)

    nodes = nx.draw_networkx_nodes(G, pos, ax=ax1,
                                   node_size=nodo_sizes,
                                   node_color=nodo_colors,
                                   cmap=plt.cm.plasma,
                                   vmin=0, vmax=max(bc.values()) if bc else 1)
    nx.draw_networkx_edges(G, pos, ax=ax1,
                           edge_color=edge_colors,
                           width=edge_widths,
                           alpha=0.7)

    # Etiquetas solo para ciudades con alta centralidad
    threshold = sorted(bc.values(), reverse=True)[:15][-1] if bc else 0
    labels = {n: n for n in G.nodes() if bc.get(n, 0) >= threshold}
    nx.draw_networkx_labels(G, pos, labels, ax=ax1,
                             font_size=7, font_color='white',
                             font_weight='bold')

    plt.colorbar(nodes, ax=ax1, label='Betweenness Centrality', fraction=0.03)
    ax1.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

    # Panel derecho: top centralidades
    ax2 = axes[1]
    ax2.set_facecolor('#0A0A1A')
    ax2.set_title("Top 15 Ciudades por Betweenness Centrality",
                  color='white', fontsize=14, pad=15)

    top15 = sorted(bc.items(), key=lambda x: x[1], reverse=True)[:15]
    ciudades_top = [x[0] for x in top15]
    valores_top = [x[1] for x in top15]
    colores_bar = plt.cm.plasma(np.linspace(0.2, 0.9, 15))

    bars = ax2.barh(ciudades_top[::-1], valores_top[::-1], color=colores_bar[::-1])
    ax2.set_xlabel("Betweenness Centrality", color='white')
    ax2.tick_params(colors='white')
    ax2.spines['bottom'].set_color('#444')
    ax2.spines['left'].set_color('#444')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    for bar, val in zip(bars, valores_top[::-1]):
        ax2.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                 f'{val:.4f}', va='center', ha='left', color='white', fontsize=9)

    plt.tight_layout()
    path_out = "grafo_red_vial.png"
    plt.savefig(path_out, dpi=150, bbox_inches='tight',
                facecolor='#0A0A1A', edgecolor='none')
    plt.close()
    return path_out


def graficar_mst(G, mst, titulo="Árbol de Expansión Mínima - Red Vial"):
    """Grafica el MST sobre el grafo completo."""
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    fig.patch.set_facecolor('#0A0A1A')
    ax.set_facecolor('#0A0A1A')
    ax.set_title(titulo, color='white', fontsize=15, pad=15)

    pos = {ciudad: (lon, lat) for ciudad, (lat, lon) in CIUDADES_COLOMBIA.items()
           if ciudad in G.nodes()}

    # Red completa (tenue)
    nx.draw_networkx_edges(G, pos, ax=ax,
                           edge_color='#333355', width=1, alpha=0.4)
    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_size=80, node_color='#444466', alpha=0.5)

    # MST encima
    mst_pos = {n: pos[n] for n in mst.nodes() if n in pos}
    nx.draw_networkx_edges(mst, mst_pos, ax=ax,
                           edge_color='#CE93D8', width=3, alpha=0.9)
    nx.draw_networkx_nodes(mst, mst_pos, ax=ax,
                           node_size=150, node_color='#AB47BC')
    nx.draw_networkx_labels(mst, mst_pos, ax=ax,
                             font_size=7, font_color='white')

    mst_total = sum(d['distancia'] for _, _, d in mst.edges(data=True))
    ax.text(0.02, 0.02,
            f"MST (Kruskal): {mst.number_of_edges()} aristas | "
            f"Distancia total: {mst_total:,.0f} km",
            transform=ax.transAxes, color='#CE93D8',
            fontsize=11, va='bottom',
            bbox=dict(boxstyle='round', facecolor='#1A1A2E', alpha=0.8))

    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    plt.tight_layout()
    path_out = "mst_red_vial.png"
    plt.savefig(path_out, dpi=150, bbox_inches='tight',
                facecolor='#0A0A1A', edgecolor='none')
    plt.close()
    return path_out


# ─────────────────────────────────────────────────────────────
# 5. REPORTE EN CONSOLA
# ─────────────────────────────────────────────────────────────

def separador(char="═", n=65):
    print(char * n)

def titulo(texto):
    separador()
    print(f"  {texto}")
    separador()

def subtitulo(texto):
    print(f"\n  ── {texto} ──")

def imprimir_reporte_ruta(origen, destino, resultados):
    """Imprime el reporte completo de rutas óptimas."""
    titulo(f"ANÁLISIS DE RUTA ÓPTIMA: {origen} → {destino}")

    colores_term = {
        "distancia": "\033[94m",  # azul
        "tiempo":    "\033[92m",  # verde
        "costo":     "\033[93m",  # amarillo
        "riesgo":    "\033[91m",  # rojo
    }
    RESET = "\033[0m"

    for criterio, res in resultados.items():
        if res is None:
            print(f"\n  ⚠️  Sin ruta encontrada para criterio: {criterio}")
            continue

        color = colores_term.get(criterio, "")
        print(f"\n{color}  ▶ {res['info']['label']}{RESET}")
        print(f"    Ruta: {' → '.join(res['path'])}")
        print(f"    Tramos: {res['n_tramos']} | "
              f"Distancia: {res['distancia_km']:.1f} km | "
              f"Tiempo: {res['tiempo_h']*60:.0f} min | "
              f"Estado vías: {res['estado_promedio']*100:.0f}%")


def imprimir_metricas(G, centralidad, vulnerabilidad, metricas):
    titulo("MÉTRICAS DEL GRAFO - RED VIAL NACIONAL")

    subtitulo("Propiedades Generales")
    print(f"    Nodos (ciudades):     {metricas['n_nodos']}")
    print(f"    Aristas (carreteras): {metricas['n_aristas']}")
    print(f"    Densidad del grafo:   {metricas['densidad']:.4f}")
    print(f"    Grado promedio:       {metricas['grado_promedio']:.2f}")
    print(f"    Diámetro:             {metricas['diametro']} saltos")
    print(f"    Radio:                {metricas['radio']} saltos")
    print(f"    Componentes conexas:  {metricas['n_componentes']}")

    subtitulo("Top 10 - Betweenness Centrality (Intermediación)")
    bc = centralidad["betweenness"]
    for i, (ciudad, val) in enumerate(sorted(bc.items(), key=lambda x: -x[1])[:10], 1):
        bar = "█" * int(val * 60)
        print(f"    {i:2}. {ciudad:<22} {val:.4f}  {bar}")

    subtitulo("Top 10 - Closeness Centrality (Cercanía)")
    cc = centralidad["closeness"]
    for i, (ciudad, val) in enumerate(sorted(cc.items(), key=lambda x: -x[1])[:10], 1):
        print(f"    {i:2}. {ciudad:<22} {val:.4f}")

    subtitulo("Top 10 - Grado (Conexiones directas)")
    deg = centralidad["grado_raw"]
    for i, (ciudad, val) in enumerate(sorted(deg.items(), key=lambda x: -x[1])[:10], 1):
        print(f"    {i:2}. {ciudad:<22} {val} conexiones")

    subtitulo("Análisis de Vulnerabilidad")
    print(f"    Nodos de articulación: {len(vulnerabilidad['nodos_articulacion'])}")
    print(f"    Ciudades críticas: {', '.join(vulnerabilidad['nodos_articulacion'][:8])}")
    print(f"    Puentes (aristas críticas): {len(vulnerabilidad['puentes'])}")
    print(f"    Conectividad algebraica: {vulnerabilidad['conectividad_algebraica']:.4f}")
    print(f"    Ciudad más crítica (mayor BC): {vulnerabilidad['nodo_mas_critico']}")
    print(f"    Componentes si se elimina: {vulnerabilidad['componentes_sin_critico']}")


# ─────────────────────────────────────────────────────────────
# 6. FUNCIÓN PRINCIPAL
# ─────────────────────────────────────────────────────────────

def main(origen=None, destino=None, eliminar=None):
    print("\n" + "═"*65)
    print("  RED VIAL NACIONAL DE COLOMBIA - ANÁLISIS DE GRAFOS")
    print("  Proyecto Final · Matemáticas Discretas")
    print("═"*65 + "\n")

    # ── Construir grafo ──
    print("  [1/7] Construyendo grafo de la red vial...")
    G = construir_grafo()

    # ── Métricas del grafo ──
    print("  [2/7] Calculando métricas del grafo...")
    metricas = metricas_grafo(G)

    # ── Análisis de centralidad ──
    print("  [3/7] Analizando centralidad (Betweenness, Closeness, Eigenvector)...")
    centralidad = analisis_centralidad(G)

    # ── Vulnerabilidad ──
    print("  [4/7] Analizando vulnerabilidad (nodos de articulación, puentes)...")
    vulnerabilidad = analisis_vulnerabilidad(G)

    # ── MST ──
    print("  [5/7] Calculando árbol de expansión mínima (Kruskal)...")
    mst, mst_dist, mst_tiempo = arbol_expansion_minima(G)

    # ── Dijkstra ──
    resultados_ruta = None
    if origen and destino:
        if origen not in CIUDADES_COLOMBIA:
            print(f"\n  ⚠️  Ciudad de origen '{origen}' no encontrada.")
            print(f"  Ciudades disponibles: {', '.join(sorted(CIUDADES_COLOMBIA.keys()))}")
            origen, destino = None, None
        elif destino not in CIUDADES_COLOMBIA:
            print(f"\n  ⚠️  Ciudad de destino '{destino}' no encontrada.")
            print(f"  Ciudades disponibles: {', '.join(sorted(CIUDADES_COLOMBIA.keys()))}")
            origen, destino = None, None
        else:
            print(f"  [6/7] Calculando rutas óptimas: {origen} → {destino} (4 criterios)...")
            resultados_ruta = dijkstra_multicriterio(G, origen, destino)
    else:
        print("  [6/7] Sin ruta específica. (Usa --origen / --destino para calcular ruta)")

    # ── Simulación de eliminación de ciudad ──
    resultado_eliminacion = None
    if eliminar:
        if eliminar not in CIUDADES_COLOMBIA:
            print(f"\n  ⚠️  Ciudad '{eliminar}' no encontrada.")
            print(f"  Ciudades disponibles: {', '.join(sorted(CIUDADES_COLOMBIA.keys()))}")
        else:
            print(f"  [6b/7] Simulando eliminación de: {eliminar}...")
            resultado_eliminacion = simular_eliminacion_ciudad(G, eliminar)

    # ── Imprimir reportes ──
    imprimir_metricas(G, centralidad, vulnerabilidad, metricas)

    if resultados_ruta:
        imprimir_reporte_ruta(origen, destino, resultados_ruta)

    if resultado_eliminacion:
        imprimir_reporte_eliminacion(resultado_eliminacion)

    print(f"\n  MST (Kruskal): {mst.number_of_edges()} aristas | "
          f"Distancia total: {mst_dist:,.0f} km")

    # ── Generar visualizaciones ──
    print("\n  [7/7] Generando visualizaciones...")

    # Mapa Folium
    print("      → Mapa interactivo (Folium)...")
    m = crear_mapa_base(G, centralidad)

    if resultados_ruta:
        colores_rutas = {
            "distancia": "#2196F3",
            "tiempo":    "#4CAF50",
            "costo":     "#FF9800",
            "riesgo":    "#F44336",
        }
        for criterio, res in resultados_ruta.items():
            nombre = res["info"]["label"] if res else criterio
            agregar_ruta_mapa(m, G, res, criterio,
                              color=colores_rutas[criterio],
                              nombre=nombre)

    # Si se pidió eliminar una ciudad, añadir esa capa al mapa
    if resultado_eliminacion:
        agregar_eliminacion_mapa(m, G, resultado_eliminacion)

    agregar_mst_mapa(m, mst)
    agregar_nodos_criticos(m, G, vulnerabilidad)
    agregar_leyenda(m, origen, destino, resultados_ruta)
    folium.LayerControl(collapsed=False).add_to(m)

    map_path = "red_vial_colombia.html"
    m.save(map_path)
    print(f"      ✓ Mapa guardado: {map_path}")

    # Gráficas matplotlib
    print("      → Gráfico de grafo abstracto...")
    g1 = graficar_grafo_abstracto(G, centralidad)
    print(f"      ✓ Guardado: {g1}")

    print("      → Gráfico del MST...")
    g2 = graficar_mst(G, mst)
    print(f"      ✓ Guardado: {g2}")

    print("\n" + "═"*65)
    print("  ✅ ANÁLISIS COMPLETO")
    print(f"     Mapa interactivo: {map_path}")
    print(f"     Grafo abstracto:  {g1}")
    print(f"     MST:              {g2}")
    print("═"*65 + "\n")

    return G, centralidad, vulnerabilidad, mst, resultados_ruta, resultado_eliminacion


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Red Vial Colombia - Análisis de Grafos")
    parser.add_argument("--origen",   type=str, default=None, help="Ciudad de origen para ruta óptima")
    parser.add_argument("--destino",  type=str, default=None, help="Ciudad de destino para ruta óptima")
    parser.add_argument("--eliminar", type=str, default=None,
                        help="Ciudad a eliminar para simular su impacto en la red. Ej: --eliminar Bogotá")
    args = parser.parse_args()

    main(origen=args.origen, destino=args.destino, eliminar=args.eliminar)
