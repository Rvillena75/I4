# =========================================================
# VRPTW + Atractivo Visual
# Uso:
#    python I1.py [--data-dir <carpeta>]
#      [--alpha-base 0.0] [--alpha-visual 0.1] [--alpha-seed <val>]
#      [--alpha-one <val>]
#      [--iters 2000]
#      [--export-csv] [--no-verify] [--no-alns] [--no-maps] [--verbose]
#      [--maps-dir <carpeta>] [--progress]
#      [--alpha-grid "0,0.05,0.1,0.2"] [--plot-alpha]
#      [--save-summary] [--replay-summary <json>] [--replay-csv <csv>]
# =========================================================

import os, sys, math, random, json, argparse, datetime
from typing import List, Tuple, Optional
import numpy as np
import pandas as pd
import folium
from numba import njit

@njit(fastmath=True, cache=True)
def fast_compute_schedule(route_array, a, b, service, tmat, start_node_a):
    n = len(route_array)
    # Creamos un array de enteros para los tiempos (más rápido que listas)
    T = np.zeros(n, dtype=np.int32) 
    
    # El tiempo del primer nodo es la apertura del depósito (o start_at)
    T[0] = start_node_a 
    
    for k in range(1, n):
        i = route_array[k-1]
        j = route_array[k]
        
        # Lógica de tiempos: T_previo + servicio + viaje
        # tmat[i, j] debe ser entero (int32) para máxima velocidad
        arrive = T[k-1] + service[i] + tmat[i, j]
        
        # Esperar si llegamos muy temprano (Ventana de tiempo inicio)
        if arrive < a[j]:
            T[k] = a[j]
        else:
            T[k] = arrive
            
        # Romper si llegamos muy tarde (Ventana de tiempo fin)
        if T[k] > b[j]:
            # Retornamos False y el array (aunque esté incompleto, no sirve)
            return False, T 
            
    return True, T

try:
    from tqdm import tqdm
    HAS_TQDM = True
except Exception:
    HAS_TQDM = False
    class tqdm:
        def __init__(self, total=None, disable=False, desc=""):
            self.total = total; self.n = 0; self.disable = disable
            if not disable: print(f"[{desc}] iniciando...")
        def update(self, n=1):
            if self.disable: return
            self.n += n
            if self.total:
                pct = int(self.n*100/self.total)
                if self.n == 1 or self.n == self.total or self.n % max(1, self.total//20) == 0:
                    print(f"  {pct:3d}% ({self.n}/{self.total})")
        def set_postfix(self, **kw): pass
        def close(self):
            if not self.disable: print("  listo.")

# ----------------- JSON encoder para NumPy -----------------
class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)): return int(obj)
        if isinstance(obj, (np.floating,)): return float(obj)
        if isinstance(obj, (np.ndarray,)): return obj.tolist()
        return super().default(obj)
    
# ----------------- Helpers -----------------
def hhmm_to_sec(x):
    if x is None: return None
    if isinstance(x, float) and math.isnan(x): return None
    if isinstance(x, (int, float)): return int(x)
    s = str(x).strip()
    if not s: return None
    parts = s.split(':')
    try:
        if len(parts)==2: h,m=map(int,parts); return h*3600+m*60
        if len(parts)==3: h,m,sec=map(int,parts); return h*3600+m*60+sec
        val=float(s); return int(val*3600)
    except: return None

def haversine_m(lat1, lon1, lat2, lon2):
    R=6371000.0
    p1,p2=math.radians(lat1), math.radians(lat2)
    dphi=math.radians(lat2-lat1)
    dlamb=math.radians(lon2-lon1)
    a=math.sin(dphi/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dlamb/2)**2
    return 2*R*math.asin(math.sqrt(a))

# ----------------- CLI / rutas de datos -----------------
SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))

def parse_args():
    ap = argparse.ArgumentParser(description="VRPTW + Atractivo Visual (Solomon I1 + ALNS) [rápido]")
    ap.add_argument("--data-dir", type=str, default=None, help="Carpeta con CSV (o VRP_DATA_DIR)")
    # alfas
    ap.add_argument("--alpha-base", type=float, default=0.0, help="Peso compacidad (caso base)")
    ap.add_argument("--alpha-visual", type=float, default=0.6, help="Peso compacidad (visual)")
    ap.add_argument("--alpha-seed", type=float, default=None, help="α compacidad al sembrar (default: alpha-visual)")
    ap.add_argument("--alpha-one", type=float, default=None,
                      help="Si se define, ejecuta una sola vez para ese α (sin escenarios base/visual).")
    # ALNS
    ap.add_argument("--iters", type=int, default=2000, help="Iteraciones ALNS")
    ap.add_argument("--seed", type=int, default=999, help="Semilla aleatoria")
    ap.add_argument("--qmin", type=float, default=0.10, help="Fracción mínima de nodos a remover")
    ap.add_argument("--qmax", type=float, default=0.35, help="Fracción máxima de nodos a remover")
    ap.add_argument("--temp0", type=float, default=50, help="Temperatura inicial")
    ap.add_argument("--cooling", type=float, default=0.999, help="Factor de enfriamiento")
    ap.add_argument("--patience", type=int, default=300, help="Paciencia sin mejoras")
    ap.add_argument("--Tmin", type=float, default=1e-5, help="Temperatura mínima")
    # I/O y flags de velocidad
    ap.add_argument("--export-csv", action="store_true", help="Exporta un ÚNICO CSV con todas las rutas")
    ap.add_argument("--no-verify", action="store_true", help="No ejecutar verificador de restricciones (más rápido)")
    ap.add_argument("--no-alns", action="store_true", help="Desactivar ALNS (solo Solomon)")
    ap.add_argument("--no-maps", action="store_true", help="No generar mapas HTML")
    ap.add_argument("--speed-kmh", type=float, default=None, help="Velocidad para inferir tiempos si falta times.csv")
    ap.add_argument("--theme", type=str, default="light", help="Tema de mapa: light/dark")
    ap.add_argument("--palette", type=str, default="tableau10", help="Paleta colores")
    ap.add_argument("--verbose", action="store_true", help="Logs adicionales")
    ap.add_argument("--maps-dir", type=str, default=None, help="Carpeta de salida para mapas HTML (default: DATA_DIR)")
    ap.add_argument("--progress", action="store_true", help="Mostrar barra de progreso en ALNS")
    # === BARRIDO DE α ===
    ap.add_argument("--alpha-grid", type=str, default=None,
                      help='Lista de alfas a evaluar, ej: "0,0.05,0.1,0.2"')
    ap.add_argument("--plot-alpha", action="store_true",
                      help="Guardar gráfico PNG de costo operativo vs compacidad (índice) vs α")
    # === Recuperación de resultados ===
    ap.add_argument("--save-summary", action="store_true",
                      help="Guarda un JSON con el resumen de la corrida")
    ap.add_argument("--replay-summary", type=str, default=None,
                      help="Imprime la tabla a partir de un JSON guardado (sin recalcular)")
    ap.add_argument("--replay-csv", type=str, default=None,
                      help="Reconstruye métricas/tabla desde un routes_all_*.csv (sin optimizar)")
    ap.add_argument("--lambda-sweep", action="store_true", 
                    help="Ejecuta análisis de sensibilidad de los pesos Lambda (Vcomp, Inter, Intra, CH)")
    return ap.parse_args()

def resolve_data_dir(cli_dir: Optional[str]):
    if cli_dir and os.path.isdir(cli_dir): return os.path.abspath(cli_dir)
    env_dir = os.getenv("VRP_DATA_DIR")
    if env_dir and os.path.isdir(env_dir): return os.path.abspath(env_dir)
    return SCRIPT_DIR

def now_tag():
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

# ----------------- Mapas util -----------------
PALETTES = {
    "tableau10": [
        "#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
        "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC",
        "#1F78B4", "#33A02C", "#E31A1C", "#FF7F00", "#6A3D9A",
        "#B15928", "#A6CEE3", "#B2DF8A", "#FB9A99", "#FDBF6F",
        "#CAB2D6", "#FFFF99", "#8DD3C7", "#FFFFB3", "#BEBADA",
        "#FB8072", "#80B1D3", "#FDB462", "#B3DE69", "#FCCDE5",
        "#D9D9D9", "#BC80BD", "#CCEBC5", "#FFED6F", "#66C2A5",
        "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854", "#FFD92F"
    ],
    "set2": [
        "#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3", "#A6D854",
        "#FFD92F", "#E5C494", "#B3B3B3"
    ],
    "bold": [
        "#1F77B4", "#D62728", "#2CA02C", "#FF7F0E", "#9467BD",
        "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF"
    ],
}
def get_palette(palette="tableau10", n=10):
    base = PALETTES.get(palette, PALETTES["tableau10"])
    return [base[i % len(base)] for i in range(n)]
def get_tiles(theme="light"):
    tl=theme.lower()
    if tl in ("dark","dark_matter","oscuro"): return "CartoDB dark_matter"
    if tl in ("light","claro","positron"):     return "CartoDB positron"
    return "OpenStreetMap"

def map_solution_standard(routes, fname, title="Solución",
                          theme="light", palette="tableau10",
                          weight=4, opacity=0.95, show_legend=True,
                          depot_coords=None, coords=None):
    try:
        if depot_coords is None or coords is None:
            raise ValueError("depot_coords y coords son requeridos")
        dep_lat, dep_lon = depot_coords

        m = folium.Map(location=[dep_lat, dep_lon],
                       zoom_start=11, tiles=get_tiles(theme), control_scale=True)
        
        depot_icon_color = "black" if theme.lower().startswith("light") else "lightgray"
        folium.Marker([dep_lat, dep_lon], tooltip="Depósito",
                      icon=folium.Icon(color=depot_icon_color, icon="home", prefix="fa")).add_to(m)

        colors = get_palette(palette, n=len(routes))
        
        for idx, val in enumerate(routes):
            r = val[0] # <--- FIX: Extraer ruta de la tupla (r, T, cap, [id])
            
            route_clients_only = r[1:-1] 
            if not route_clients_only: continue 

            points = [coords[n] for n in route_clients_only]

            if len(points) > 1:
                folium.PolyLine(points, color=colors[idx], weight=weight, opacity=opacity,
                                tooltip=f"{title} | Veh {idx+1}").add_to(m)
            
            for node_idx in route_clients_only:
                folium.CircleMarker(
                    location=coords[node_idx],
                    radius=4, color=colors[idx], fill=True,
                    fill_color=colors[idx], fill_opacity=1.0,
                    popup=f"Cliente {node_idx}", tooltip=f"Veh {idx+1}"
                ).add_to(m)

        if show_legend:
             fg = '#222' if theme.lower().startswith('light') else '#EEE'
             bg = 'rgba(255,255,255,0.85)' if theme.lower().startswith('light') else 'rgba(30,30,30,0.75)'
             labels = "".join(
                f"<div style='display:flex;align-items:center;margin:2px 0;'>"
                f"<span style='display:inline-block;width:14px;height:14px;background:{colors[i]};"
                f"border-radius:3px;margin-right:6px;'></span>Veh {i+1}</div>"
                for i in range(len(routes))
             )
             html = f"""
             <div style="position: fixed; bottom: 14px; left: 14px; z-index: 9999;
                         background: {bg}; color: {fg};
                         padding: 8px 10px; border-radius: 8px; font-size: 12px;">
               <div style="font-weight:600;margin-bottom:6px;">{title}</div>
               {labels}
             </div>"""
             folium.Marker(location=[-90,0], icon=folium.DivIcon(html=html)).add_to(m)

        m.save(fname)
        print(f"[MAP] {os.path.abspath(fname)}")
    except Exception as e:
        print(f"[MAP][ERROR] No se pudo guardar {fname}: {e}")

# ----------------- Constantes del Modelo Visual -----------------

# λ por defecto (puedes modificar estos pesos si quieres)
LAMBDA_VIS_DEFAULT = (0.25, 0.25, 0.25, 0.25)  # Vcomp, InterC, IntraC, CH

# Variable global para los FCs (se calculará dinámicamente)
FCs_av = None 

def calculate_dynamic_fcs(c_base, kpis_base):
    """
    Calcula los factores de corrección usando RATIO DIRECTO (Opción 1).
    FC = Costo_Base / KPI_Base
    """
    vc, inter, intra, ch = kpis_base
    
    # Usamos max(1.0, val) para evitar división por cero si un KPI es perfecto (0)
    # y para evitar factores infinitos.
    fc1 = c_base / max(1.0, vc)      # Vcomp
    fc2 = c_base / max(1.0, inter)   # InterC
    fc3 = c_base / max(1.0, intra)   # IntraC
    fc4 = c_base / max(1.0, ch)      # CH

    print(f"\n[AUTO-FC] Factores Calculados (Ratio Directo vs Costo {c_base:,.0f}):")
    print(f"  Vcomp ({vc:,.0f})  -> FC1={fc1:.2f}")
    print(f"  Inter ({inter:.0f})      -> FC2={fc2:.2f}")
    print(f"  Intra ({intra:.0f})      -> FC3={fc3:.2f}")
    print(f"  CH    ({ch:.0f})       -> FC4={fc4:.2f}")
    
    return (fc1, fc2, fc3, fc4)
# ==========================================================

# ----------------- Main -----------------
def main():
    global FCs_av
    args = parse_args()

    if args.replay_summary:
        replay_summary_json(args.replay_summary)
        return

    DATA_DIR = resolve_data_dir(args.data_dir)
    tag = now_tag()
    MAPS_DIR = os.path.abspath(args.maps_dir) if args.maps_dir else DATA_DIR
    os.makedirs(MAPS_DIR, exist_ok=True)

    def p(name: str) -> str: return os.path.join(DATA_DIR, name)

    # Validación de archivos
    expected = ['demands.csv','distances.csv','times.csv','overview.csv','vehicles.csv','costs.csv']
    missing = [f for f in expected if not os.path.isfile(p(f))]
    if missing:
        allow_missing_times = ('times.csv' in missing) and (args.speed_kmh is not None)
        other_missing = [m for m in missing if not (allow_missing_times and m=='times.csv')]
        if other_missing:
            print("[ERROR] Faltan CSV en:", DATA_DIR)
            for m in other_missing: print(" -", m)
            sys.exit(1)

    if args.verbose:
        print(f"[INFO] DATA_DIR = {DATA_DIR}")
        print(f"[INFO] MAPS_DIR = {MAPS_DIR}")
        print("[INFO] Semilla =", args.seed)

    random.seed(args.seed)
    np.random.seed(args.seed)

    # ----------------- Carga de datos -----------------
    dem = pd.read_csv(p('demands.csv'))
    dis = pd.read_csv(p('distances.csv'))
    ov  = pd.read_csv(p('overview.csv'))
    veh = pd.read_csv(p('vehicles.csv'))
    cost= pd.read_csv(p('costs.csv'))
    has_times = os.path.isfile(p('times.csv'))
    tim = pd.read_csv(p('times.csv')) if has_times else None
    if (not has_times) and args.verbose:
        print("[WARN] times.csv no encontrado. Se inferirán tiempos con speed-kmh =", args.speed_kmh)

    # ----------------- Parámetros de costo y jornada -----------------
    beta    = float(cost.get('cost_per_meter', pd.Series([1.0])).iloc[0])
    F_fix  = float(cost.get('fixed_route_cost', pd.Series([0.0])).iloc[0])
    gammaC = float(cost.get('cost_per_vehicle_capacity', pd.Series([0.0])).iloc[0])

    # Soporte columnas alternativas
    lat_col = 'depot_latitude' if 'depot_latitude' in ov.columns else ('depot_lat' if 'depot_lat' in ov.columns else None)
    lon_col = 'depot_longitude' if 'depot_longitude' in ov.columns else ('depot_lon' if 'depot_lon' in ov.columns else None)
    if lat_col is None or lon_col is None:
        raise KeyError("overview.csv debe incluir columnas depot_latitude/depot_longitude (o depot_lat/depot_lon).")

    depot_lat = float(ov[lat_col].iloc[0])
    depot_lon = float(ov[lon_col].iloc[0])
    start_at  = hhmm_to_sec(ov['start_at'].iloc[0]) or 0
    end_at    = hhmm_to_sec(ov['end_at'].iloc[0])   or (start_at + 8*3600)

    # 1. Crear un DataFrame solo con ID y Capacidad
    veh_df = veh[['id', 'capacity']].copy()
    veh_df['capacity'] = pd.to_numeric(veh_df['capacity'], errors='coerce').fillna(0).astype(float)
    
    # 2. ORDENAR EL DATAFRAME COMPLETO por capacidad (Pequeño -> Grande)
    veh_df = veh_df.sort_values(by='capacity', ascending=True).reset_index(drop=True)
    
    # 3. Extraer las listas sincronizadas
    Q_vec = veh_df['capacity'].tolist()
    ID_vec = veh_df['id'].tolist() # <--- Nueva lista de IDs ordenados
    
    if not Q_vec: 
        Q_vec = [1e12]
        ID_vec = ["V_VIRTUAL"]

    # ----------------- Definición de nodos -----------------
    n_clients = len(dem)
    DEP_OUT, DEP_IN = 0, n_clients+1
    n_nodes = n_clients + 2

    # Función auxiliar para consistencia con Gurobi y evitar errores de flotante
    def clean_coord(val): return round(float(val), 6)

    # Leer depósito con redondeo
    depot_lat = clean_coord(ov[lat_col].iloc[0])
    depot_lon = clean_coord(ov[lon_col].iloc[0])

    coords = {DEP_OUT:(depot_lat,depot_lon), DEP_IN:(depot_lat,depot_lon)}
    
    # Leer clientes con redondeo
    for i,(la,lo) in enumerate(zip(dem['latitude'], dem['longitude']), start=1):
        coords[i] = (clean_coord(la), clean_coord(lo))

    demand  = np.zeros(n_nodes, dtype=float)
    service = np.zeros(n_nodes, dtype=int)
    a = np.zeros(n_nodes, dtype=int)
    b = np.full(n_nodes, end_at, dtype=int)

    demand[1:n_clients+1]  = pd.to_numeric(dem['size'], errors='coerce').fillna(0).to_numpy()
    service[1:n_clients+1] = pd.to_numeric(dem['stop_time'], errors='coerce').fillna(0).astype(int).to_numpy()

    tw_s = dem['tw_start'] if 'tw_start' in dem.columns else pd.Series([None]*n_clients)
    tw_e = dem['tw_end']   if 'tw_end'   in dem.columns else pd.Series([None]*n_clients)
    for i in range(1, n_clients+1):
        ai = hhmm_to_sec(tw_s.iloc[i-1]); bi = hhmm_to_sec(tw_e.iloc[i-1])
        a[i] = ai if ai is not None else start_at
        b[i] = bi if bi is not None else end_at
    a[DEP_OUT] = start_at
    b[DEP_IN]  = end_at
    service[DEP_OUT] = 0
    service[DEP_IN]  = 0

    # ----------------- Matrices dist/tiempo -----------------
    def build_matrix_from_long(df, val_col):
        olat, olon = 'origin_latitude','origin_longitude'
        dlat, dlon = 'destination_latitude','destination_longitude'
        
        # Inicializar con infinito
        M = np.full((n_nodes, n_nodes), 1e9, dtype=float)
        np.fill_diagonal(M, 0.0)

        # Crear diccionario reverso: Coord -> Lista de IDs (para manejar duplicados como 0 y 49)
        rev = {}
        for i, coord in coords.items():
            if coord not in rev:
                rev[coord] = []
            rev[coord].append(i)
        
        count_found = 0
        for _,r in df.iterrows():
            try:
                # Usamos clean_coord para asegurar coincidencia
                o = (clean_coord(r[olat]), clean_coord(r[olon]))
                d = (clean_coord(r[dlat]), clean_coord(r[dlon]))
                
                # Obtener lista de nodos origen y destino posibles para estas coordenadas
                origins = rev.get(o, [])
                destinations = rev.get(d, [])
                
                val = float(r[val_col])

                # Llenar la matriz para TODAS las combinaciones válidas
                for i in origins:
                    for j in destinations:
                        if i != j: 
                            M[i,j] = val
                
                if origins and destinations:
                    count_found += 1
            except:
                continue
        
        if args.verbose:
            print(f"[INFO] Matriz '{val_col}': {count_found} líneas de CSV procesadas.")
            
        return M

    dist = build_matrix_from_long(dis, 'distance')

    if has_times:
        tmat = build_matrix_from_long(tim, 'time')
    else:
        if args.speed_kmh is None or args.speed_kmh <= 0:
            print("[ERROR] Para inferir tiempos se requiere --speed-kmh > 0.")
            sys.exit(1)
        speed_mps = args.speed_kmh * 1000.0 / 3600.0
        tmat = np.where(dist>0, dist / speed_mps, 0.0)

    # tiempos enteros rápidos
    tmat = (tmat + 0.5).astype(np.int32)

    # para compacidad (en KILÓMETROS)
    euclid = np.zeros((n_nodes, n_nodes), dtype=float)
    for i in range(1, n_clients+1):
        for j in range(1, n_clients+1):
            if i==j: continue
            # Dividimos por 1000.0 para que la unidad sea KM en lugar de M
            euclid[i,j] = haversine_m(*coords[i], *coords[j]) / 1000.0

    IS_CLIENT = np.zeros(n_nodes, dtype=bool)
    IS_CLIENT[1:n_clients+1] = True

    # =========================================================================
    #  PREPARACIÓN PARA NUMBA (WRAPPER)
    #  Hacemos esto AQUÍ para convertir las matrices a int32 una sola vez.
    # =========================================================================
    
    # Casteamos explícitamente a int32 para máxima compatibilidad con Numba
    a_int32 = a.astype(np.int32)
    b_int32 = b.astype(np.int32)
    service_int32 = service.astype(np.int32)
    tmat_int32 = tmat.astype(np.int32) # Ya era int32, pero aseguramos
    start_val_int32 = int(a[DEP_OUT])

    # ----------------- Utilidades de horarios y métricas -----------------
    
    # ESTA ES LA NUEVA FUNCIÓN (WRAPPER)
    def compute_schedule(route: List[int]) -> Tuple[bool, List[int]]:
        # 1. Convertir la lista de Python a Array Numpy Int32 (Numba lo necesita)
        r_arr = np.array(route, dtype=np.int32)

        # 2. Llamar a la función compilada que está arriba del todo
        is_feasible, T_arr = fast_compute_schedule(
            r_arr, 
            a_int32, 
            b_int32, 
            service_int32, 
            tmat_int32, 
            start_val_int32
        )

        # 3. Retornar resultado
        if not is_feasible:
            return False, []
        
        # Convertimos de vuelta a lista de Python (.tolist()) porque el resto 
        # de tu código (funciones de costo, alns, etc.) espera listas estándar.
        return True, T_arr.tolist()

    def route_distance(route: List[int]) -> float:
        return float(np.sum([dist[route[i], route[i+1]] for i in range(len(route)-1)]))

    def route_demand(route: List[int]) -> float:
        return float(np.sum([demand[n] for n in route if IS_CLIENT[n]]))

    def route_compact_cost(route: List[int]) -> float:
        cl=[n for n in route if IS_CLIENT[n]]
        if not cl: return 0.0
        tot=0.0
        for p in range(len(cl)):
            u=cl[p]
            tot+=float(np.sum(euclid[u, cl[p+1:]]))
        return tot

    def route_operational_cost(route: List[int], cap: float) -> float:
        return beta*route_distance(route) + (F_fix + gammaC*cap)

    # --- Funciones Agregadoras (Unpacking seguro) ---
    def solution_oper_cost(routes) -> float:
        # Usa índices para soportar tuplas de 3 o 4 elementos
        return float(sum(route_operational_cost(val[0], val[2]) for val in routes))

    def solution_compact_cost(routes) -> float:
        # Usa índices para seguridad
        return float(sum(route_compact_cost(val[0]) for val in routes))
    
    # MODELO SIMPLE: Z = (1-α)*C + α*V  (C=operativo, V=compacidad)
    def model_objective(routes, alpha):
        C = solution_oper_cost(routes)
        V = solution_compact_cost(routes)
        return (1.0 - alpha) * C + alpha * V

    def solution_total_time_seconds(routes) -> int:
        # val[0] es la ruta
        return int(sum(route_total_time_seconds(val[0]) for val in routes))

    def solution_makespan_seconds(routes) -> int:
        return int(max([route_total_time_seconds(val[0]) for val in routes] or [0]))

    def route_total_time_seconds(route: List[int]) -> int:
        feas, T = compute_schedule(route)
        if not feas or not T: return 0
        return int(max(0, T[-1] - a[DEP_OUT]))

    def solution_route_balance(routes):
        durations = []
        for val in routes:
            r = val[0]
            valid, T = compute_schedule(r) 
            if not valid or not T: continue
            durations.append(T[-1] - T[0])
        if not durations: return 0.0
        return float(np.std(durations))

    def _fmt_hhmm(ss):
        val = int(ss); h = val // 3600; m = (val % 3600) // 60
        return f"{float(ss)/3600.0:.2f}"

    # Geometría básica para cruces y cascos convexos
    def _pt_from_node(i: int):
        lat, lon = coords[i]
        return (float(lon), float(lat))

    def _orient(a_pt, b_pt, c_pt):
        (ax, ay), (bx, by), (cx, cy) = a_pt, b_pt, c_pt
        val = (by - ay) * (cx - bx) - (bx - ax) * (cy - by)
        if abs(val) < 1e-9: return 0
        return 1 if val > 0 else 2

    def _on_segment(a_pt, b_pt, c_pt):
        (ax, ay), (bx, by), (cx, cy) = a_pt, b_pt, c_pt
        return (min(ax, cx) - 1e-9 <= bx <= max(ax, cx) + 1e-9 and
                min(ay, cy) - 1e-9 <= by <= max(ay, cy) + 1e-9)

    def segments_intersect(p1, q1, p2, q2) -> bool:
        o1 = _orient(p1, q1, p2)
        o2 = _orient(p1, q1, q2)
        o3 = _orient(p2, q2, p1)
        o4 = _orient(p2, q2, q1)

        if o1 != o2 and o3 != o4:
            return True
        if o1 == 0 and _on_segment(p1, p2, q1): return True
        if o2 == 0 and _on_segment(p1, q2, q1): return True
        if o3 == 0 and _on_segment(p2, p1, q2): return True
        if o4 == 0 and _on_segment(p2, q1, q2): return True
        return False

    def convex_hull(points):
        pts = sorted(set(points))
        if len(pts) <= 1:
            return pts
        lower = []
        for p in pts:
            while len(lower) >= 2:
                (x1,y1) = lower[-2]
                (x2,y2) = lower[-1]
                (x3,y3) = p
                cross = (x2-x1)*(y3-y1) - (y2-y1)*(x3-x1)
                if cross <= 0:
                    lower.pop()
                else:
                    break
            lower.append(p)
        upper = []
        for p in reversed(pts):
            while len(upper) >= 2:
                (x1,y1) = upper[-2]
                (x2,y2) = upper[-1]
                (x3,y3) = p
                cross = (x2-x1)*(y3-y1) - (y2-y1)*(x3-x1)
                if cross <= 0:
                    upper.pop()
                else:
                    break
            upper.append(p)
        hull = lower[:-1] + upper[:-1]
        return hull

    def point_in_polygon(pt, poly) -> bool:
        x, y = pt
        inside = False
        n = len(poly)
        if n < 3:  # degenerado
            return False
        j = n - 1
        for i in range(n):
            xi, yi = poly[i]
            xj, yj = poly[j]
            intersect = ((yi > y) != (yj > y)) and \
                        (x < (xj - xi) * (y - yi) / (yj - yi + 1e-15) + xi)
            if intersect:
                inside = not inside
            j = i
        return inside

    def compute_inter_intra_C(routes):
        segs_per_route = []
        for val in routes:
            r = val[0] # <--- FIX: Acceso seguro a ruta
            segs = []
            for k in range(len(r)-1):
                i, j = r[k], r[k+1]
                if not (IS_CLIENT[i] or IS_CLIENT[j]): continue
                p1 = _pt_from_node(i); p2 = _pt_from_node(j)
                segs.append((i, j, p1, p2))
            segs_per_route.append(segs)

        # InterC
        interC = 0; K = len(segs_per_route)
        for k in range(K):
            for l in range(k+1, K):
                for (i1,j1,p1,q1) in segs_per_route[k]:
                    for (i2,j2,p2,q2) in segs_per_route[l]:
                        if segments_intersect(p1,q1,p2,q2): interC += 1

        # IntraC
        intraC = 0
        for segs in segs_per_route:
            m = len(segs)
            for s in range(m):
                i1,j1,p1,q1 = segs[s]
                for t in range(s+1, m):
                    i2,j2,p2,q2 = segs[t]
                    if len({i1,j1,i2,j2}) < 4: continue
                    if segments_intersect(p1,q1,p2,q2): intraC += 1
        return float(interC), float(intraC)

    def compute_CH(routes):
        hulls = []
        for val in routes:
            r = val[0] # <--- FIX
            clients = [n for n in r if IS_CLIENT[n]]
            if len(clients) < 3: continue
            pts = [_pt_from_node(i) for i in clients]
            hull = convex_hull(pts)
            if len(hull) >= 3: hulls.append(hull)
        
        if not hulls: return 0.0

        overlapped_clients = 0
        for i in range(1, n_clients+1):
            pt = _pt_from_node(i); c = 0
            for hull in hulls:
                if point_in_polygon(pt, hull): c += 1
            if c >= 2: overlapped_clients += 1

        overlapped_hulls = 0
        H = len(hulls)
        for a in range(H):
            for b in range(a+1, H):
                hull1 = hulls[a]; hull2 = hulls[b]; intersects = False
                for i in range(len(hull1)):
                    p1 = hull1[i]; q1 = hull1[(i+1) % len(hull1)]
                    for j in range(len(hull2)):
                        p2 = hull2[j]; q2 = hull2[(j+1) % len(hull2)]
                        if segments_intersect(p1, q1, p2, q2): intersects = True; break
                    if intersects: break
                if not intersects:
                    if point_in_polygon(hull1[0], hull2) or point_in_polygon(hull2[0], hull1): intersects = True
                if intersects: overlapped_hulls += 1

        return float(overlapped_clients + overlapped_hulls)

    def compute_visual_kpis(routes):
        Vcomp = solution_compact_cost(routes)
        interC, intraC = compute_inter_intra_C(routes)
        CH_val = compute_CH(routes)
        return Vcomp, interC, intraC, CH_val
    
    # ----------------- Funciones de Costo y Verificación -----------------

    def visual_objective(C_oper: float,
                         kpis_tuple: Tuple[float,float,float,float],
                         alpha: float,
                         lambdas_vis: Tuple[float,float,float,float],
                         FCs_vis: Tuple[float,float,float,float]):
        Vc, interC, intraC, CHv = kpis_tuple
        l1,l2,l3,l4 = lambdas_vis
        f1,f2,f3,f4 = FCs_vis
        
        Vesc = (l1*f1*Vc +
                l2*f2*interC +
                l3*f3*intraC +
                l4*f4*CHv)
        Z_av = (1.0 - alpha) * C_oper + alpha * Vesc
        return Z_av, Vesc

    USE_EUCLIDEAN_FOR_DIJ = True

    def dij_for_compact(i, j):
        if i==j or i in (DEP_OUT, DEP_IN) or j in (DEP_OUT, DEP_IN): return 0.0
        return float(euclid[i,j] if USE_EUCLIDEAN_FOR_DIJ else dist[i,j])

    # --- Funciones de Verificación ---
    
    def build_x_u_y_from_routes(routes):
        K = len(routes)
        x = np.zeros((K, n_nodes, n_nodes), dtype=int)
        u = np.zeros(K, dtype=int)
        y = np.zeros((n_nodes, K), dtype=int)
        
        for k, val in enumerate(routes):
            r = val[0] 
            has_client = any(IS_CLIENT[n] for n in r)
            u[k] = 1 if has_client else 0
            for a_idx in range(len(r)-1):
                i, j = r[a_idx], r[a_idx+1]
                x[k, i, j] = 1
            for node in r:
                if IS_CLIENT[node]:
                    y[node, k] = 1
        return x, u, y

    def build_T_from_routes(routes):
        T_global = np.zeros(n_nodes, dtype=float)
        T_global[DEP_OUT] = a[DEP_OUT]
        T_end_k = np.zeros(len(routes), dtype=float)
        
        for k, val in enumerate(routes):
            r = val[0] 
            feas, T = compute_schedule(r)
            if not feas: return None, None
            for idx, node in enumerate(r):
                T_global[node] = T[idx]
            T_end_k[k] = T[-1]
        return T_global, T_end_k

    def linearize_z_from_y(y):
        K = y.shape[1]
        z = {}
        for k in range(K):
            for i in range(1, n_clients+1):
                for j in range(i+1, n_clients+1):
                    z[(k,i,j)] = 1 if (y[i,k]==1 and y[j,k]==1) else 0
        return z

    def check_constraints(routes, alpha, fcs_vis=None, lambdas_vis=None):
        # Z simple por defecto
        z_val = model_objective(routes, alpha)
        
        # Si tenemos factores visuales, calculamos el Z_av real para el reporte
        if fcs_vis and lambdas_vis:
            C_op = solution_oper_cost(routes)
            kpis = compute_visual_kpis(routes) 
            z_val, _ = visual_objective(C_op, kpis, alpha, lambdas_vis, fcs_vis)

        if args.no_verify:
            return {'violations': {}, 'Z': z_val}
            
        rep = { 'violations': {}, 'Z': None }
        
        x, u, y = build_x_u_y_from_routes(routes)
        T, T_end_k = build_T_from_routes(routes)
        
        if T is None:
            rep['violations']['schedule'] = 'Infactible en compute_schedule'
            rep['Z'] = float('inf'); return rep
            
        # (2) cobertura
        cover_ok=True; cover_viols=[]
        for i in range(1, n_clients+1):
            lhs = 0
            for k in range(len(routes)):
                for j in list(range(1,n_clients+1))+[DEP_IN]:
                    if j!=i: lhs += x[k,i,j]
            if lhs != 1:
                cover_ok=False; cover_viols.append((i, lhs))
        rep['violations']['(2)'] = None if cover_ok else cover_viols
        
        # (3) flujo
        flow_ok=True; flow_viols=[]
        for k in range(len(routes)):
            for i in range(1, n_clients+1):
                out_i = sum(x[k,i,j] for j in list(range(1,n_clients+1))+[DEP_IN] if j!=i)
                in_i  = sum(x[k,h,i] for h in [DEP_OUT]+list(range(1,n_clients+1)) if h!=i)
                if out_i != in_i:
                    flow_ok=False; flow_viols.append((k,i,out_i,in_i))
        rep['violations']['(3)'] = None if flow_ok else flow_viols
        
        # (4)-(5) activación
        act1_ok=True; act1=[]; act2_ok=True; act2=[]
        for k in range(len(routes)):
            lhs_out = sum(x[k,DEP_OUT,j] for j in range(1,n_clients+1))
            lhs_in  = sum(x[k,i,DEP_IN] for i in range(1,n_clients+1))
            if lhs_out != u[k]: act1_ok=False; act1.append((k,lhs_out,u[k]))
            if lhs_in  != u[k]: act2_ok=False; act2.append((k,lhs_in,u[k]))
        rep['violations']['(4)'] = None if act1_ok else act1
        rep['violations']['(5)'] = None if act2_ok else act2
        
        # (6) capacidad
        cap_ok=True; cap_viols=[]
        for k, val in enumerate(routes):
            r = val[0]      # Ruta
            cap_k = val[2]  # Capacidad
            
            load = sum(demand[i] for i in r if IS_CLIENT[i])
            if load - cap_k > 1e-9:
                cap_ok=False; cap_viols.append((k, load, cap_k))
        rep['violations']['(6)'] = None if cap_ok else cap_viols
        
        # (7) tiempo
        time_ok = True; time_viols=[]
        for k in range(len(routes)):
            for i in range(n_nodes):
                for j in range(n_nodes):
                    if j == DEP_IN: continue
                    if x[k, i, j] == 1:
                        lhs = T[j]
                        rhs = T[i] + service[i] + tmat[i, j]
                        if lhs + 1e-6 < rhs - 1e-6:
                            time_ok=False; time_viols.append((k,i,j,lhs,rhs))
        rep['violations']['(7)'] = None if time_ok else time_viols
        
        # (8) ventanas
        tw_ok=True; tw_viols=[]
        for i in range(1, n_clients + 1):
            if not (a[i] - 1e-6 <= T[i] <= b[i] + 1e-6):
                tw_ok=False; tw_viols.append((i,T[i],a[i],b[i]))
        rep['violations']['(8)'] = None if tw_ok else tw_viols
        
        # (9) T0 y retorno
        nine_ok=True; nine_viols=[]
        if abs(T[DEP_OUT] - a[DEP_OUT]) > 1e-6:
            nine_ok=False; nine_viols.append(('T0!=a0', T[DEP_OUT], a[DEP_OUT]))
        for k in range(len(routes)):
            for i in range(n_nodes):
                if i == DEP_IN: continue
                if x[k, i, DEP_IN] == 1:
                    lhs = T_end_k[k]
                    rhs = T[i] + service[i] + tmat[i, DEP_IN]
                    if lhs + 1e-6 < rhs - 1e-6:
                        nine_ok=False; nine_viols.append((k,i,lhs,rhs))
        rep['violations']['(9)'] = None if nine_ok else nine_viols
        
        # (11)-(13) z linealizado con y
        z = linearize_z_from_y(y)
        glover_ok=True; glover_viols=[]
        for k in range(len(routes)):
            for i in range(1, n_clients+1):
                for j in range(i+1, n_clients+1):
                    lhs = z[(k,i,j)]
                    if lhs > y[i,k]: glover_ok=False; glover_viols.append(('11',k,i,j,lhs,y[i,k]))
                    if lhs > y[j,k]: glover_ok=False; glover_viols.append(('12',k,i,j,lhs,y[j,k]))
                    if lhs < (y[i,k] + y[j,k] - 1): glover_ok=False; glover_viols.append(('13',k,i,j,lhs,y[i,k],y[j,k]))
        rep['violations']['(11-13)'] = None if glover_ok else glover_viols
        
        rep['Z'] = z_val
        return rep

# ----------------- Algoritmo 1: Solomon I1 (Construcción) -----------------
    ALPHA_I1, LAMBDA_I1 = 0.6, 1.0
    TOPK = 8

    def best_insertion_for(route, T_route, u, cap_used, cap_lim, alpha_comp=0.0):
        if cap_used + demand[u] > cap_lim:
            return (False, -1, 1e18, None)
        deltas=[]
        for p in range(len(route)-1):
            i, j = route[p], route[p+1]
            deltas.append((dist[i,u]+dist[u,j]-dist[i,j], p))
        mask = np.zeros(n_nodes, dtype=bool)
        rc_clients = [n for n in route if IS_CLIENT[n]]
        if rc_clients:
            mask[np.array(rc_clients, dtype=int)] = True
        best=(False,-1,1e18,None)
        for _, p in sorted(deltas, key=lambda x:x[0])[:TOPK]:
            i, j = route[p], route[p+1]
            cand = route[:p+1]+[u]+route[p+1:]
            feas, T_new = compute_schedule(cand)
            if not feas:
                continue
            delta_dist = dist[i,u]+dist[u,j]-dist[i,j]
            T_old_j = T_route[p+1]; T_new_j = T_new[p+2]
            delta_time = max(0, T_new_j - T_old_j)
            # ponderación (1-α)*dist + α*comp + término de tiempo
            C1 = (1.0 - alpha_comp) * float(delta_dist) + ALPHA_I1 * float(delta_time)
            if alpha_comp > 0.0 and rc_clients:
                C1 += alpha_comp * float(np.sum(euclid[u, mask]))
            if C1 < best[2]:
                best = (True, p+1, C1, T_new)
        return best

    # ----------------- Helper: Asignación Óptima de Flota -----------------
    def fit_fleet_to_routes(routes_nodes_list, sorted_fleet_caps):
        """
        Asigna vehículos a rutas minimizando el COSTO FIJO total.
        Retorna: Lista de tuplas (route, T, cap, truck_original_idx)
        """
        routes_reqs = []
        for i, r in enumerate(routes_nodes_list):
            load = sum(demand[n] for n in r if IS_CLIENT[n])
            routes_reqs.append({
                'id': i, 'load': load, 'nodes': r,
                'feasible_trucks': [] 
            })
        
        # Mapeamos índice -> capacidad
        available_trucks = {i: cap for i, cap in enumerate(sorted_fleet_caps)}
        
        for req in routes_reqs:
            for t_idx, cap in available_trucks.items():
                if cap >= req['load']:
                    req['feasible_trucks'].append(t_idx)
            if not req['feasible_trucks']: return None

        routes_reqs.sort(key=lambda x: len(x['feasible_trucks']))
        
        assigned_routes = []
        used_trucks = set()
        
        for req in routes_reqs:
            best_truck_idx = -1
            # Buscar el primer camión disponible (el más pequeño factible)
            for t_idx in req['feasible_trucks']:
                if t_idx not in used_trucks:
                    best_truck_idx = t_idx
                    break
            
            if best_truck_idx == -1: return None 
            
            used_trucks.add(best_truck_idx)
            assigned_cap = sorted_fleet_caps[best_truck_idx]
            
            feas, T = compute_schedule(req['nodes'])
            if not feas: return None
            
            # --- CAMBIO: Retornamos también el best_truck_idx ---
            assigned_routes.append((req['nodes'], T, assigned_cap, best_truck_idx))
            
        return assigned_routes

    # ----------------- Algoritmo 1: Solomon I1 (RESTORED: Fleet Aware Construction) -----------------
    def solomon_I1(alpha_comp_for_seed=0.0):
        d0 = {u: dist[DEP_OUT,u] for u in range(1,n_clients+1)}
        unassigned = set(range(1,n_clients+1))
        routes = []
        
        # Pool de vehículos disponibles: (capacidad, ID_original)
        # Ordenados por capacidad (Pequeño -> Grande) para usar la lógica "Smallest First"
        fleet_pool = sorted(zip(Q_vec, ID_vec), key=lambda x: x[0])
        
        # Backup por si se acaban los vehículos reales
        max_cap_backup = fleet_pool[-1][0] if fleet_pool else 1e12

        while unassigned:
            
            # --- SELECCIÓN DE VEHÍCULO ---
            # Buscamos el vehículo más pequeño disponible que pueda servir al menos a un cliente restante
            selected_cap = None
            selected_id = "V_VIRTUAL"
            found_idx = -1
            
            if not fleet_pool:
                # Se acabaron los camiones, usamos virtual
                selected_cap = max_cap_backup
            else:
                for idx, (cap, vid) in enumerate(fleet_pool):
                    # Chequeo rápido: ¿Cabe algún cliente por demanda?
                    can_fit = False
                    for u in unassigned:
                        if demand[u] <= cap:
                            # Chequeo de tiempo básico 0->u->0
                            if compute_schedule([DEP_OUT, u, DEP_IN])[0]:
                                can_fit = True
                                break
                    if can_fit:
                        selected_cap = cap
                        selected_id = vid
                        found_idx = idx
                        break
                
                if found_idx != -1:
                    fleet_pool.pop(found_idx)
                else:
                    # Ningún camión restante sirve
                    selected_cap = max_cap_backup
                    fleet_pool = [] # Descartar resto

            # --- CONSTRUCCIÓN ---
            # Buscar semillas factibles para este vehículo específico
            feasibles = [u for u in unassigned if demand[u]<=selected_cap and compute_schedule([DEP_OUT,u,DEP_IN])[0]]
            
            if not feasibles:
                print(f"[ERROR SOLOMON] Imposible asignar clientes: {list(unassigned)}")
                break
            
            # Semilla
            seed = max(feasibles, key=lambda u: d0[u])
            r = [DEP_OUT, seed, DEP_IN]
            _, T_r = compute_schedule(r)
            cap_used = demand[seed]
            unassigned.remove(seed)
            
            # Inserción
            while True:
                cand=[]
                for u in list(unassigned):
                    ok, pos, score, Tn = best_insertion_for(r, T_r, u, cap_used, selected_cap, alpha_comp=alpha_comp_for_seed)
                    if ok: cand.append((u,pos,score,Tn))
                if not cand: break
                
                u, pos, _, Tn = max(cand, key=lambda x: LAMBDA_I1*d0[x[0]] - x[2])
                r = r[:pos]+[u]+r[pos:]
                T_r = Tn
                cap_used += demand[u]
                unassigned.remove(u)
            
            # Guardamos la ruta con el ID del camión seleccionado
            # (Para mantener compatibilidad con las funciones de costo que usan indices 0 y 2, esto es perfecto)
            # El índice 3 es el ID, que se usa en el CSV export.
            # OJO: fit_fleet retornaba el índice numérico del camión original. Aquí retornamos el ID string.
            # Para compatibilidad con el exportador CSV, ajustaremos main luego.
            routes.append((r, T_r, selected_cap, selected_id))
            
        return routes, None

    # ----------------- Algoritmo 2: ALNS (Mejora) -----------------
    
    class RouteCache:
        __slots__ = ("nodes", "T", "cap_lim", "load", "dist", "comp", "mask")
        def __init__(self, nodes, T, cap_lim):
            self.nodes = nodes[:]
            self.T = T[:] if T is not None else []
            self.cap_lim = cap_lim
            self.load = sum(demand[n] for n in nodes if IS_CLIENT[n])
            self.dist = sum(dist[nodes[i], nodes[i+1]] for i in range(len(nodes)-1))
            cl = [n for n in nodes if IS_CLIENT[n]]
            self.comp = 0.0
            for i in range(len(cl)):
                ui = cl[i]
                self.comp += float(np.sum(euclid[ui, cl[i+1:]]))
            self.mask = np.zeros(n_nodes, dtype=bool)
            if cl:
                self.mask[np.array(cl, dtype=int)] = True
        
        # Esta es la función de costo SIMPLE (usada por greedy_repair)
        def total_cost(self, alpha):
            used = np.any(self.mask)
            fix = (F_fix + gammaC*self.cap_lim) if used else 0.0
            C = beta*self.dist + fix
            V = self.comp
            return (1.0 - alpha) * C + alpha * V

    def make_caches(routes_base):
        caches = []
        # routes_base ahora trae 4 valores: (r, T, cap, truck_id_string)
        for val in routes_base:
            r, T, cap = val[0], val[1], val[2]
            # Ignoramos truck_idx dentro del cache de ALNS, solo nos importa capacidad
            if T is None:
                feas, T = compute_schedule(r)
                if not feas: return None
            caches.append(RouteCache(r, T, cap))
        return caches

    def clone_caches(caches):
        return [RouteCache(rc.nodes, rc.T, rc.cap_lim) for rc in caches]

    def best_insertion_cached(rc: RouteCache, u: int, alpha_comp=0.0):
        best = (False, -1, 1e18, None, None, None)
        if rc.load + demand[u] > rc.cap_lim:
            return best
        delta_comp_u = float(np.sum(euclid[u, rc.mask])) if (alpha_comp>0.0 and np.any(rc.mask)) else 0.0
        for p in range(len(rc.nodes)-1):
            i, j = rc.nodes[p], rc.nodes[p+1]
            delta_dist = dist[i, u] + dist[u, j] - dist[i, j]
            cand = rc.nodes[:p+1] + [u] + rc.nodes[p+1:]
            feas, T_new = compute_schedule(cand)
            if not feas: continue
            # Z delta = (1-α)*β*Δdist + α*Δcomp
            deltaZ = (1.0 - alpha_comp) * (beta * delta_dist) + (alpha_comp * delta_comp_u)
            if deltaZ < best[2]:
                best = (True, p+1, deltaZ, T_new, delta_dist, delta_comp_u)
        return best

    def regret_repair(caches: List[RouteCache], removed: List[int], alpha: float, k_regret: int = 3):
        remain = removed[:]
        
        while remain:
            regret_list = [] 
            
            # 1. Calcular costos y arrepentimiento para TODOS los clientes restantes
            for u in remain:
                insert_costs = [] 
                
                for ri, rc in enumerate(caches):
                    ok, pos, dZ, Tn, dDist, dComp = best_insertion_cached(rc, u, alpha_comp=alpha)
                    if ok:
                        insert_costs.append((dZ, ri, pos, Tn, dDist, dComp))
                
                if not insert_costs:
                    continue 
                
                insert_costs.sort(key=lambda x: x[0])
                best_insert = insert_costs[0]
                
                regret_score = 0.0
                if len(insert_costs) > 1:
                    for i in range(1, min(k_regret, len(insert_costs))):
                        regret_score += (insert_costs[i][0] - best_insert[0])
                else:
                    regret_score = float('inf') 
                    
                regret_list.append((u, regret_score, best_insert))
            
            if not regret_list:
                return None 

            regret_list.sort(key=lambda x: x[1], reverse=True)
            u_to_insert, score, best_data = regret_list[0]
            
            dZ, ri, pos, Tn, dDist, dComp = best_data
            rc = caches[ri]
            rc.nodes = rc.nodes[:pos] + [u_to_insert] + rc.nodes[pos:]
            rc.T = Tn
            rc.load += demand[u_to_insert]
            rc.dist += dDist
            rc.comp += dComp
            rc.mask[u_to_insert] = True
            
            remain.remove(u_to_insert)
            
        return caches

    def shaw_selection(all_clients, q):
        if not all_clients: return []
        seed = random.choice(all_clients)
        sim = []
        for v in all_clients:
            if v == seed: continue
            score = euclid[seed, v] + 0.01*abs(a[seed]-a[v]) + 0.01*abs(b[seed]-b[v])
            sim.append((score, v))
        sim.sort(key=lambda x: x[0])
        return [seed] + [v for _, v in sim[:max(0, q-1)]]

    def worst_removal(caches: List[RouteCache], q: int, alpha: float, p_power=3.0):
        """
        Versión estocástica: Elige los peores, pero con probabilidad.
        p_power alto = más determinístico (greedy).
        p_power bajo = más aleatorio.
        """
        candidates = []
        for rc in caches:
            for k in range(1, len(rc.nodes) - 1):
                u = rc.nodes[k]
                i, j = rc.nodes[k-1], rc.nodes[k+1]
                
                # Costo de tener a u en la ruta (Distancia + Compacidad)
                cost_dist = dist[i, u] + dist[u, j] - dist[i, j]
                
                # Compacidad: diferencia si lo quitamos
                # (Simplificación rápida: solo miramos sus vecinos inmediatos para no recalcular todo)
                cost_comp = 0.0
                if alpha > 0:
                    # Cálculo aproximado local para velocidad
                    cost_comp = float(np.sum(euclid[u, rc.mask])) 

                total_cost_u = (1.0 - alpha) * (beta * cost_dist) + (alpha * cost_comp)
                candidates.append((total_cost_u, u))
        
        # Ordenar por costo descendente (los más caros primero)
        candidates.sort(key=lambda x: x[0], reverse=True)
        
        # Selección Estocástica (Roulette Wheel basada en rango)
        to_remove_set = set()
        while len(to_remove_set) < q and candidates:
            # Elegir un índice aleatorio sesgado hacia el principio (los peores)
            # y = rand^p. Si p=1 uniforme. Si p>1 sesgado al 0.
            idx = int(len(candidates) * (random.random()**p_power))
            # Por seguridad
            idx = min(idx, len(candidates)-1)
            
            _, u = candidates.pop(idx) # Sacar de la lista para no repetir
            to_remove_set.add(u)
            
        return list(to_remove_set)

    # ----------------- Algoritmo 2: ALNS (Mejorado / Fleet Matching) -----------------
    def alns(routes_base,
             iters=2000, q_frac=(0.1,0.4),
             temp0=1.0, cooling=0.999,
             patience=600, T_min=1e-5,
             seed=42, alpha=0.0, alpha_insertion=None,
             fcs_vis=None, lambdas_vis=None):
        
        # --- Cost Helper ---
        def calculate_full_solution_cost(routes_tuples, alpha_val, fcs, lambdas):
            C_op = solution_oper_cost(routes_tuples)
            if fcs is None or lambdas is None:
                V_comp = solution_compact_cost(routes_tuples)
                return (1.0 - alpha_val) * C_op + alpha_val * V_comp
            kpis = compute_visual_kpis(routes_tuples)
            Z_av, _ = visual_objective(C_op, kpis, alpha_val, lambdas, fcs)
            return Z_av

        if alpha_insertion is None: alpha_insertion = alpha
        random.seed(seed)
        
        # Datos de Flota Global para el reajuste final
        global_fleet = sorted(Q_vec.copy())
        max_cap_ref = global_fleet[-1] if global_fleet else 1e12

        current_routes = routes_base
        current_cost = calculate_full_solution_cost(current_routes, alpha, fcs_vis, lambdas_vis)
        
        best_routes = current_routes
        best_cost = current_cost
        
        curr_caches = make_caches(current_routes) 

        nC = n_clients
        q_min = max(1,int(q_frac[0]*nC)); q_max = max(q_min,int(q_frac[1]*nC))
        T = temp0; last_best_it = 0; accepted = 0; improvements = 0; it_done = 0
        stop_reason = f"iters={iters}"

        pbar = tqdm(total=iters, disable=not args.progress, desc=f"ALNS α={alpha}")
        
        try:
            for it in range(1, iters+1):
                it_done = it
                if T <= T_min: stop_reason="T_min"; break
                if (it - last_best_it) >= patience: stop_reason="patience"; break

                # --- PASO A: Relajar Capacidades ---
                # Usamos max_cap_ref para permitir movimientos flexibles durante destroy/repair
                work_caches = [RouteCache(rc.nodes, rc.T, max_cap_ref) for rc in curr_caches]
                
                # --- PASO B: Destroy ---
                op_choice = random.choice(["random", "shaw", "worst"])
                all_clients = [u for rc in work_caches for u in rc.nodes if IS_CLIENT[u]]
                
                if not all_clients: pbar.update(1); continue
                q = random.randint(q_min, min(len(all_clients), q_max))
                
                if op_choice == "random": to_remove = random.sample(all_clients, q)
                elif op_choice == "shaw": to_remove = shaw_selection(all_clients, q)
                else: to_remove = worst_removal(work_caches, q, alpha_insertion)
                
                removed = []
                for u in to_remove:
                    for rc in work_caches:
                        if u in rc.nodes:
                            idx = rc.nodes.index(u)
                            i, j = rc.nodes[idx-1], rc.nodes[idx+1]
                            rc.dist += dist[i,j] - dist[i,u] - dist[u,j]
                            rc.load -= demand[u]
                            if np.any(rc.mask): rc.comp -= float(np.sum(euclid[u, rc.mask]))
                            del rc.nodes[idx]
                            rc.mask[u] = False
                            removed.append(u)
                            break
                
                work_caches = [rc for rc in work_caches if any(IS_CLIENT[n] for n in rc.nodes)]
                
                # --- PASO C: Repair ---
                repaired_caches = regret_repair(work_caches, removed, alpha_insertion, k_regret=3)
                
                if repaired_caches is None:
                    T *= cooling; pbar.update(1); continue
                
                # --- PASO D: Re-Asignación de Flota ---
                # Como ALNS rompe la estructura original, necesitamos volver a ajustar la flota óptima
                candidate_nodes = [rc.nodes for rc in repaired_caches if any(IS_CLIENT[n] for n in rc.nodes)]
                assigned_solution = fit_fleet_to_routes(candidate_nodes, global_fleet)
                
                if assigned_solution is None:
                    T *= cooling; pbar.update(1); continue
                
                # assigned_solution es [(nodes, T, cap, idx), ...]. Convertimos el idx a ID real
                # (Nota: fit_fleet retorna índice, necesitamos mapearlo a ID si queremos consistencia, 
                #  pero para el costo solo importa nodes, T, cap)
                
                # Ajuste rápido para costos: solo usamos los 3 primeros elementos
                # (nodes, T, cap) es lo que esperan las funciones de costo
                routes_for_cost = [(x[0], x[1], x[2]) for x in assigned_solution]
                
                cand_cost = calculate_full_solution_cost(routes_for_cost, alpha, fcs_vis, lambdas_vis)
                
                diff = cand_cost - current_cost
                if diff < 0 or random.random() < math.exp(-diff / max(1e-9, T)):
                    accepted += 1
                    
                    # Reconstruimos la solución con IDs reales para 'current_routes'
                    current_solution_with_ids = []
                    for (r_nodes, r_T, r_cap, r_idx) in assigned_solution:
                        # Recuperamos el ID usando el índice original
                        veh_id = ID_vec[r_idx] if 0 <= r_idx < len(ID_vec) else "V_VIRTUAL"
                        current_solution_with_ids.append((r_nodes, r_T, r_cap, veh_id))
                    
                    current_routes = current_solution_with_ids
                    current_cost = cand_cost
                    curr_caches = make_caches(current_routes)
                    
                    if cand_cost < best_cost - 1e-9:
                        best_cost = cand_cost
                        best_routes = current_routes
                        last_best_it = it
                        improvements += 1
                
                T *= cooling
                if HAS_TQDM and args.progress:
                    pbar.set_postfix(best=f"{best_cost:,.0f}", T=f"{T:.3g}")
                pbar.update(1)
        finally:
            pbar.close()
            
        return best_routes, best_cost, dict(iters_done=it_done, stop_reason=stop_reason)
    
    # ==========================================================
    # NUEVO: LÓGICA DE BARRIDO DE LAMBDAS (SIMPLEX)
    # ==========================================================

    def generate_lambda_scenarios(steps=2):
        """
        Genera escenarios distribuyendo el peso en un simplex.
        Barre cada componente de 0.0 a 1.0, el resto se reparte equitativamente.
        """
        scenarios = []
        # 1. Escenario Central
        scenarios.append(("Balanceado", (0.25, 0.25, 0.25, 0.25)))
        
        # 2. Barridos Univariados
        thetas = [i / steps for i in range(steps + 1)]
        components = ["Vcomp", "InterC", "IntraC", "CH"]
        
        for i, name in enumerate(components):
            for theta in thetas:
                if abs(theta - 0.25) < 1e-4: continue # Ya está en balanceado
                
                rest = (1.0 - theta) / 3.0
                vec = [rest, rest, rest, rest]
                vec[i] = theta
                
                # Normalizar por seguridad numérica
                s = sum(vec)
                vec = tuple([x/s for x in vec])
                
                label = f"Foco_{name}_{theta:.2f}"
                scenarios.append((label, vec))
        return scenarios

    def run_lambda_sweep_simplex(args, maps_dir):
        print("\n" + "="*80)
        print(" BARRIDO DE SENSIBILIDAD DE LAMBDAS (SIMPLEX)")
        print("="*80)

        # 1. CALIBRACIÓN (FCs Fijos)
        # Usamos Alpha=0 para obtener magnitudes naturales
        print("[1/3] Calibrando Factores (Baseline Alpha=0)...")
        r_seed, _ = solomon_I1(alpha_comp_for_seed=0.0)
        
        # Ejecutamos optimización base para tener costos reales
        if not args.no_alns:
            # Usamos una configuración rápida pero decente para calibrar
            r_base, _, _ = alns(r_seed, iters=min(args.iters, 1000), 
                                seed=args.seed, alpha=0.0, fcs_vis=None, lambdas_vis=None)
        else:
            r_base = r_seed

        c_base = solution_oper_cost(r_base)
        kpis_base = compute_visual_kpis(r_base)
        fixed_fcs = calculate_dynamic_fcs(c_base, kpis_base)
        print(f"[INFO] FCs Fijados: {fixed_fcs}")

        # 2. GENERAR ESCENARIOS
        scenarios = generate_lambda_scenarios(steps=2)
        
        # Alpha fijo para que los Lambdas tengan efecto visible
        ALPHA_FIXED = 0.4 
        print(f"[INFO] Usando Alpha={ALPHA_FIXED} constante para aislar efecto de Lambdas.")

        results = []
        total = len(scenarios)
        
        # 3. EJECUCIÓN
        for idx, (label, vec_lambda) in enumerate(scenarios, 1):
            print(f"  > Escenario {idx}/{total}: {label} | λ={vec_lambda}")
            
            # A. Semilla (Alpha medio)
            r_sol, _ = solomon_I1(alpha_comp_for_seed=ALPHA_FIXED)
            
            # B. ALNS con vector lambda específico
            if not args.no_alns:
                r_final, Z_final, _ = alns(
                    r_sol, iters=args.iters, seed=args.seed,
                    alpha=ALPHA_FIXED, alpha_insertion=ALPHA_FIXED,
                    fcs_vis=fixed_fcs,       # FCs constantes
                    lambdas_vis=vec_lambda   # <--- VARIABLE DE ESTUDIO
                )
            else:
                r_final = r_sol
            
            # C. Guardar Métricas
            kpis = compute_visual_kpis(r_final)
            op_cost = solution_oper_cost(r_final)
            
            results.append({
                "scenario": label,
                "L_Vcomp": vec_lambda[0], "L_Inter": vec_lambda[1],
                "L_Intra": vec_lambda[2], "L_CH": vec_lambda[3],
                "Vehicles": len(r_final),
                "Oper_Cost": op_cost,
                "KPI_Vcomp": kpis[0], "KPI_Inter": kpis[1],
                "KPI_Intra": kpis[2], "KPI_CH": kpis[3],
                "Z_Total": model_objective(r_final, ALPHA_FIXED)
            })

        # 4. EXPORTAR
        df = pd.DataFrame(results)
        out_file = os.path.join(maps_dir, f"lambda_sensitivity_{tag}.csv")
        df.to_csv(out_file, index=False)
        print(f"\n[DONE] Resultados en: {out_file}")

# === utilidades de barrido de α ==========================
    def parse_alpha_grid(s: Optional[str]):
        if not s: return None
        out=[]
        for tok in s.split(","):
            tok=tok.strip()
            if not tok: continue
            out.append(float(tok))
        return out if out else None

    def run_for_alpha(alpha_value: float, iters: int, qmin: float, qmax: float,
                      temp0: float, cooling: float, patience: int, Tmin: float,
                      seed: int, do_alns: bool):
        
        # --- CORRECCIÓN: Reiniciar semilla para que Solomon sea determinístico ---
        random.seed(seed) 
        np.random.seed(seed)
        # -----------------------------------------------------------------------

        # Truco de Estabilidad
        seed_alpha = alpha_value
        routes_seed, _ = solomon_I1(alpha_comp_for_seed=seed_alpha)
        
        if do_alns:
            fcs_to_use = None if alpha_value == 0.0 else FCs_av
            lambdas_to_use = None if alpha_value == 0.0 else LAMBDA_VIS_DEFAULT
            
            routes_final, Z_final, _stats = alns(
                routes_base=routes_seed,
                iters=iters, q_frac=(qmin, qmax),
                temp0=temp0, cooling=cooling, patience=patience, T_min=Tmin,
                seed=seed, alpha=alpha_value, alpha_insertion=alpha_value,
                fcs_vis=fcs_to_use, lambdas_vis=lambdas_to_use
            )
            routes_use = routes_final
            Z_av = Z_final
        else:
            routes_use = routes_seed
            C_op = solution_oper_cost(routes_use)
            kpis = compute_visual_kpis(routes_use)
            Z_av, _ = visual_objective(C_op, kpis, alpha_value, LAMBDA_VIS_DEFAULT, FCs_av)

        kpis_final = compute_visual_kpis(routes_use)
        Vc, interC, intraC, CHv = kpis_final 
        C_op_final = solution_oper_cost(routes_use)

        Z_av_final, Vesc_final = visual_objective(
            C_op_final, kpis_final, alpha_value, LAMBDA_VIS_DEFAULT, FCs_av
        )
        
        balance_val = solution_route_balance(routes_use)

        dist_m_val = sum(route_distance(val[0]) for val in routes_use)

        res = {
            "alpha": alpha_value,
            "vehicles": len(routes_use),
            "distance_m": dist_m_val,
            "oper_cost": C_op_final,
            "compact_cost": Vc,
            "InterC": interC,
            "IntraC": intraC,
            "CH": CHv,
            "Vesc": Vesc_final,
            "balance_sd": balance_val,
            "total_time_s": solution_total_time_seconds(routes_use),
            "makespan_s": solution_makespan_seconds(routes_use),
            "Z_av": Z_av_final
        }
        return routes_use, Z_av_final, res

    def alpha_sweep(alpha_list: list, args, tag: str, maps_dir: str, verbose=False):
        global FCs_av
        rows=[]
        best_alpha=None
        best_Z=float("inf")
        
        # ==============================================================================
        # FASE 1: BÚSQUEDA AGRESIVA (Calibración del Piso Operativo)
        # ==============================================================================
        print("\n[SWEEP] 1. Ejecutando ALNS Base 'HARDCORE' (Alpha=0)...")
        print("[INFO] Objetivo: Encontrar el mejor costo posible para calibrar factores.")
        
        # 1. Semilla (0.0 pura)
        seed_routes, _ = solomon_I1(alpha_comp_for_seed=0.0)
        
        # 2. ALNS Extremo (Solo para el caso base)
        if not args.no_alns:
            base_routes, _, _ = alns(
                routes_base=seed_routes,
                # --- PARÁMETROS DE ALTA INTENSIDAD ---
                iters=4000,        # 20k iteraciones
                temp0=2000.0,       # Temperatura alta (tu hallazgo)
                cooling=0.9995,     # Enfriamiento lento
                patience=1500,      
                T_min=1e-8,
                # -------------------------------------
                seed=args.seed, 
                alpha=0.0, alpha_insertion=0.0,
                fcs_vis=None, lambdas_vis=None
            )
        else:
            base_routes = seed_routes

        # --- RECOLECCIÓN DE DATOS DEL CASO BASE ---
        base_vehs = len(base_routes)
        base_cost = solution_oper_cost(base_routes)
        base_kpis = compute_visual_kpis(base_routes)
        
        print(f"\n[CALIBRACIÓN] Mejor base encontrada: {base_cost:,.0f} con {base_vehs} vehículos.")
        
        # ==============================================================================
        # PASO 2: CÁLCULO DE FACTORES (SIN BLOQUEO DE FLOTA)
        # ==============================================================================
        
        # Calculamos Factores Dinámicos usando este óptimo encontrado
        FCs_av = calculate_dynamic_fcs(base_cost, base_kpis)
        
        # NOTA: Aquí eliminamos el "Fleet Lock". Q_vec se mantiene intacto.
        # Los siguientes escenarios podrán usar más o menos vehículos según logren.

        # ==============================================================================
        # PASO 3: GUARDAR EL RESULTADO BASE (Para no recalcularlo)
        # ==============================================================================
        Vc, interC, intraC, CHv = base_kpis
        Z_av_base, Vesc_base = visual_objective(base_cost, base_kpis, 0.0, LAMBDA_VIS_DEFAULT, FCs_av)
        
        dist_m_base = sum(route_distance(val[0]) for val in base_routes)
        balance_base = solution_route_balance(base_routes)
        
        res_base = {
            "alpha": 0.0,
            "vehicles": base_vehs,
            "distance_m": dist_m_base,
            "oper_cost": base_cost,
            "compact_cost": Vc,
            "InterC": interC,
            "IntraC": intraC,
            "CH": CHv,
            "Vesc": Vesc_base,
            "balance_sd": balance_base,
            "total_time_s": solution_total_time_seconds(base_routes),
            "makespan_s": solution_makespan_seconds(base_routes),
            "Z_av": Z_av_base
        }
        
        rows.append(res_base)
        best_Z = Z_av_base
        best_alpha = 0.0
        
        if verbose:
            print("[SWEEP] α       | Veh | Operativo | Compac(km) | InterC | IntraC |   CH |  Balance |    Z_av(α,λ)")
            print("[SWEEP] " + "-"*116)
            print(("[SWEEP] {alpha:<6g} | {veh:>3} | {cost:>10,.0f} | {comp:>10,.0f} | {inter:>6,.0f} | {intra:>6,.0f} | {ch:>4,.0f} | {bal:>8} | {z:>12,.0f}").format(
                alpha=res_base['alpha'], 
                veh=res_base['vehicles'], cost=res_base['oper_cost'],
                comp=res_base['compact_cost'], inter=res_base['InterC'], 
                intra=res_base['IntraC'], ch=res_base['CH'],
                bal=_fmt_hhmm(res_base['balance_sd']),
                z=res_base['Z_av']
            ))

        # ==============================================================================
        # FASE 4: BARRIDO RESTANTE (Saltando 0.0)
        # ==============================================================================
        
        # Filtramos la lista para no repetir 0.0
        remaining_alphas = [a for a in alpha_list if abs(a - 0.0) > 1e-9]
        
        for a_val in remaining_alphas:
            try:
                # Usamos parámetros normales (más rápidos) para el resto
                routes, Z, res = run_for_alpha(
                    alpha_value=a_val,
                    iters=args.iters,     
                    qmin=args.qmin, qmax=args.qmax,
                    temp0=args.temp0, cooling=args.cooling, 
                    patience=args.patience, 
                    Tmin=args.Tmin, 
                    seed=args.seed, do_alns=(not args.no_alns)
                )
                
                rows.append(res)
                if Z < best_Z - 1e-9:
                    best_Z = Z
                    best_alpha = a_val
                    
                if verbose:
                    print(("[SWEEP] {alpha:<6g} | {veh:>3} | {cost:>10,.0f} | {comp:>10,.0f} | {inter:>6,.0f} | {intra:>6,.0f} | {ch:>4,.0f} | {bal:>8} | {z:>12,.0f}").format(
                        alpha=res['alpha'], 
                        veh=res['vehicles'], cost=res['oper_cost'],
                        comp=res['compact_cost'], inter=res['InterC'], 
                        intra=res['IntraC'], ch=res['CH'],
                        bal=_fmt_hhmm(res['balance_sd']),
                        z=res['Z_av']
                    ))
            except Exception as e:
                print(f"[ERROR en alpha={a_val}] {e}")
                import traceback
                traceback.print_exc()
                # Seguimos con el siguiente alpha en lugar de morir
                continue
        df = pd.DataFrame(rows).sort_values("alpha").reset_index(drop=True)
        out_csv = os.path.join(maps_dir, f"alpha_sweep_{tag}.csv")
        df.to_csv(out_csv, index=False)
        print(f"[SWEEP] CSV de barrido guardado en: {os.path.abspath(out_csv)}")

        if args.plot_alpha:
            try:
                import matplotlib.pyplot as plt

                df = df.sort_values("alpha").reset_index(drop=True)
                alphas = df["alpha"].values
                oper   = df["oper_cost"].values.astype(float)
                vesc   = df["Vesc"].values.astype(float)

                base_idx = int(df.index[df["alpha"] == 0][0]) if (df["alpha"] == 0).any() else 0
                oper0 = oper[base_idx]
                vesc0 = vesc[base_idx]
                
                oper_idx = 100.0 * oper / max(1e-9, oper0)
                vesc_idx = 100.0 * vesc / max(1e-9, vesc0)

                fig = plt.figure(figsize=(7.2, 4.2), dpi=140)
                ax = plt.gca()

                ax.plot(alphas, oper_idx, marker="o", label="Costo operativo (índice=100 en α=0)")
                ax.plot(alphas, vesc_idx, marker="^", label="Costo Visual (Vesc) (índice=100 en α=0)")

                ax.set_xlabel("α (Peso del Atractivo Visual)")
                ax.set_ylabel("Índice (100 = Valor en α=0)")
                ax.set_title("Barrido de α: Costo Operativo vs. Costo Visual (Vesc)")
                pad = 5
                low = min(oper_idx.min(), vesc_idx.min())
                high = max(oper_idx.max(), vesc_idx.max())
                ax.set_ylim(max(0, low - pad), high + pad)
                ax.grid(True, linestyle="--", alpha=0.35)
                ax.legend(loc="best")

                png_path = os.path.join(maps_dir, f"alpha_index_cost_visual_{tag}.png")
                fig.tight_layout()
                fig.savefig(png_path)
                print(f"[PLOT] Gráfico de barrido guardado en: {os.path.abspath(png_path)}")
            except Exception as e:
                print(f"[PLOT][WARN] No se pudo generar PNG: {e}")

        print(f"[SWEEP] Fin de barrido. Mejor α encontrado ≈ {best_alpha} (Z={best_Z:,.0f})")
        return out_csv, best_alpha, best_Z

    # === REPLAY desde CSV de rutas ===========================
    def _summary_of_routes(name, routes, alpha, lambdas_vis, FCs_vis):
        C_op = solution_oper_cost(routes)
        dist_m = float(sum(route_distance(val[0]) for val in routes)) 
        
        kpis = compute_visual_kpis(routes)
        Vc, interC, intraC, CHv = kpis
        Z_av, Vesc = visual_objective(C_op, kpis, alpha, lambdas_vis, FCs_vis)
        
        return {
            "name": name,
            "alpha": float(alpha),
            "vehicles": int(len(routes)),
            "distance_m": dist_m,
            "oper_cost": C_op,
            "compact_cost": Vc,
            "total_time_s": int(solution_total_time_seconds(routes)),
            "makespan_s": int(solution_makespan_seconds(routes)),
            "InterC": float(interC),
            "IntraC": float(intraC),
            "CH": float(CHv),
            "Z_visual": float(Z_av),
            "Vesc": float(Vesc),
            "Z_model": float(model_objective(routes, alpha)),
        }

    def save_summary_json(path, meta, rows):
        obj = {"meta": meta, "rows": rows}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2, cls=NpEncoder)
        print(f"[SUMMARY] Guardado: {os.path.abspath(path)}")

    def replay_summary_json(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        rows = data.get("rows", [])
        print("\n===== REPLAY (desde resumen guardado) =====")
        print("Escenario                              | Veh | Dist (m) | Operativo | Compac  | Tiempo   | Makespan  | Z(Reporte)")
        for r in rows:
            print("{:<22} | {:>3} | {:>8,.0f} | {:>10,.0f} | {:>8,.0f} | {:>8} | {:>9} | {:>10,.0f}".format(
                f"{r['name']} α={r['alpha']}", r["vehicles"], r["distance_m"],
                r["oper_cost"], r["compact_cost"], _fmt_hhmm(int(r.get("total_time_s",0))),
                _fmt_hhmm(int(r.get("makespan_s",0))), r.get("Z_visual", r.get("Z_model", 0.0))))

    def replay_from_routes_csv(csv_path, theme="light", palette="tableau10", make_maps=False, maps_dir="."):
        df = pd.read_csv(csv_path)
        scenarios = {}
        for (sc, veh), g in df.groupby(["scenario", "vehicle"]):
            g = g.sort_values("step")
            route = g["node"].astype(int).tolist()
            cap_lim = float(g["capacity"].iloc[0]) if "capacity" in g.columns else max(Q_vec) if Q_vec else 1e12
            scenarios.setdefault(sc, []).append((route, None, cap_lim))

        def alpha_from_name(name):
            try:
                if "_a" in name:
                    return float(name.split("_a")[-1])
            except:
                pass
            return 0.0

        print("\n===== REPLAY (desde CSV de rutas) =====")
        print("Escenario                              | Veh | Dist (m) | Operativo | Compac  | Tiempo   | Makespan  | Z(Modelo)")
        for sc, routes in scenarios.items():
            a_val = alpha_from_name(sc)
            fixed=[]
            for (r, _T, cap) in routes:
                feas, T = compute_schedule(r)
                if not feas:
                    T = None
                fixed.append((r, T, cap))
            Z = model_objective(fixed, alpha=a_val) 
            dist_total = sum(route_distance(val[0]) for val in fixed)
            oper_total = sum(route_operational_cost(val[0], val[2]) for val in fixed)
            comp_total = sum(route_compact_cost(val[0]) for val in fixed)
            ttot = solution_total_time_seconds(fixed)
            mksp = solution_makespan_seconds(fixed)
            print("{:<22} | {:>3} | {:>8,.0f} | {:>10,.0f} | {:>8,.0f} | {:>8} | {:>9} | {:>10,.0f}".format(
                f"{sc} α={a_val}", len(fixed), dist_total, oper_total, comp_total,
                _fmt_hhmm(ttot), _fmt_hhmm(mksp), Z))

            if make_maps:
                t = now_tag()
                out = os.path.join(maps_dir, f"replay_{sc}_{t}.html")
                map_solution_standard(fixed, out, title=f"{sc} α={a_val}", theme=theme, palette=palette,
                                      depot_coords=(depot_lat, depot_lon), coords=coords)
                
    # ----------------- Funciones de Reporte y Orquestación -----------------

    def _print_unified_row(label, routes, alpha):
        if not routes:
            print(f"{label:<28} | ---")
            return

        veh_count = len(routes)

        dist_m = sum(route_distance(val[0]) for val in routes)

        C_op = solution_oper_cost(routes)
        time_s = solution_total_time_seconds(routes)
        make_s = solution_makespan_seconds(routes)
        bal_s = solution_route_balance(routes)

        kpis = compute_visual_kpis(routes)
        Vc, interC, intraC, CHv = kpis

        Z_av, _ = visual_objective(C_op, kpis, alpha, LAMBDA_VIS_DEFAULT, FCs_av)

        print(("{:<28} | {:>3} | {:>8,.0f} | {:>10,.0f} | {:>8} | {:>9} | {:>10,.0f} | {:>6,.0f} | {:>6,.0f} | {:>4,.0f} | {:>8} | {:>12,.0f}").format(
            label, veh_count, dist_m, C_op, _fmt_hhmm(time_s), _fmt_hhmm(make_s),
            Vc, interC, intraC, CHv, _fmt_hhmm(bal_s), Z_av))


    # ----------------- Lógica de Ejecución Principal -----------------

    if args.lambda_sweep:
        run_lambda_sweep_simplex(args, MAPS_DIR)
        return
    
    if args.replay_csv:
        replay_from_routes_csv(args.replay_csv, theme=args.theme, palette=args.palette,
                               make_maps=not args.no_maps, maps_dir=MAPS_DIR)
        return

    # MODO α ÚNICO
    if args.alpha_one is not None:
        a1 = float(args.alpha_one)
        print(f"\n===== EJECUCIÓN ÚNICA (α={a1}) =====")

        # ==============================================================================
        # CORRECCIÓN: CALIBRAR FACTORES ANTES DE EJECUTAR (Igual que en barrido)
        # ==============================================================================
        print("[INFO] Calibrando Factores con ALNS Base (alpha=0) para consistencia...")
        
        # 1. Semilla Base
        routes_calib_seed, _ = solomon_I1(alpha_comp_for_seed=0.0)
        
        # 2. Optimización Base
        if not args.no_alns:
            routes_calib, _, _ = alns(
                routes_base=routes_calib_seed,
                iters=args.iters, q_frac=(args.qmin, args.qmax),
                temp0=args.temp0, cooling=args.cooling, patience=args.patience, T_min=args.Tmin,
                seed=args.seed, alpha=0.0, alpha_insertion=0.0,
                fcs_vis=None, lambdas_vis=None
            )
        else:
            routes_calib = routes_calib_seed

        # 3. Cálculo de Factores
        c_base = solution_oper_cost(routes_calib)
        kpis_base = compute_visual_kpis(routes_calib)
        
        # Actualizamos la variable global
        FCs_av = calculate_dynamic_fcs(c_base, kpis_base)
        # ==============================================================================
        
        # --- Lógica de Semilla Fuerte (Truco de Estabilidad) ---
        seed_a1 = a1  # Usamos el valor puro
        print(f"[INFO] Generando semilla específica con α={seed_a1}...")
        routes_sol, _ = solomon_I1(alpha_comp_for_seed=seed_a1)
        # -------------------------------------------------------
        
        if not args.no_alns:
            print(f"[INFO] Iniciando ALNS (α={a1}) usando el optimizador VISUAL COMPLETO.")
            
            # Ahora FCs_av YA TIENE VALOR, no es None
            fcs_to_use = None if a1 == 0.0 else FCs_av
            lambdas_to_use = None if a1 == 0.0 else LAMBDA_VIS_DEFAULT

            routes_alns, Z_alns, _stats = alns(
                routes_base=routes_sol,
                iters=args.iters, q_frac=(args.qmin, args.qmax),
                temp0=args.temp0, cooling=args.cooling, patience=args.patience, T_min=args.Tmin,
                seed=args.seed, alpha=a1, alpha_insertion=a1,
                fcs_vis=fcs_to_use, lambdas_vis=lambdas_to_use
            )
        else:
            routes_alns, Z_alns = [], float("nan")

        print("\n===== RESULTADOS FINALES (Operativo + Atractivo Visual) =====")
        print(f"[INFO] Usando Factores de Corrección Calculados: {FCs_av}")
        print("Escenario                              | Veh | Dist (m) | Operativo | Tiempo   | Makespan  | Compac(km) | InterC | IntraC |  CH  |  Balance |    Z_av(α,λ)")
        
        _print_unified_row(f"Solomon α={a1}", routes_sol, a1)
        if not args.no_alns:
            _print_unified_row(f"ALNS    α={a1} (Full Visual)", routes_alns, a1)
        
        if args.save_summary:
            rows_sum = []
            rows_sum.append(_summary_of_routes(f"Solomon_a{a1}", routes_sol, a1, LAMBDA_VIS_DEFAULT, FCs_av))
            if not args.no_alns:
                rows_sum.append(_summary_of_routes(f"ALNS_a{a1}", routes_alns, a1, LAMBDA_VIS_DEFAULT, FCs_av))
            summary_path = os.path.join(MAPS_DIR, f"run_summary_one_{tag}.json")
            meta = { "tag": tag, "data_dir": os.path.abspath(DATA_DIR), "args": vars(args) }
            save_summary_json(summary_path, meta, rows_sum)

        if args.export_csv:
            rows=[]
            def add_rows(scenario_name, routes):
                for k, val in enumerate(routes, start=1):
                    r = val[0]; T = val[1]; cap = val[2]
                    real_veh_id = val[3] if len(val) > 3 else "V_VIRTUAL"

                    for idx, node in enumerate(r):
                        rows.append({
                            "scenario": scenario_name, 
                            "vehicle_seq": int(k),
                            "vehicle_id": real_veh_id,
                            "step": int(idx), 
                            "node": int(node),
                            "lat": float(coords[node][0]), 
                            "lon": float(coords[node][1]),
                            "arrival_time": None if (T is None or idx>=len(T)) else int(T[idx]),
                            "service": 0 if node in (DEP_OUT,DEP_IN) else int(service[node]),
                            "capacity": float(cap),
                        })
            add_rows(f"Solomon_a{a1}", routes_sol)
            if not args.no_alns: add_rows(f"ALNS_a{a1}", routes_alns)
            out_csv = os.path.join(DATA_DIR, f"routes_all_one_{tag}.csv")
            pd.DataFrame(rows).to_csv(out_csv, index=False)

        if not args.no_maps:
            t_tag = now_tag(); dep_xy = (depot_lat, depot_lon)
            print("\n===== GENERANDO MAPAS =====")
            map_solution_standard(routes_sol, os.path.join(MAPS_DIR, f"routes_map_solomon_a{a1}_{t_tag}.html"),
                                  title=f"Solomon α={a1}", theme=args.theme, palette=args.palette, depot_coords=dep_xy, coords=coords)
            if not args.no_alns:
                map_solution_standard(routes_alns, os.path.join(MAPS_DIR, f"routes_map_alns_a{a1}_{t_tag}.html"),
                                      title=f"ALNS α={a1}", theme=args.theme, palette=args.palette, depot_coords=dep_xy, coords=coords)
        return 

    # Si se pide barrido de α
    alpha_list = parse_alpha_grid(args.alpha_grid)
    if alpha_list:
        print("\n===== BARRIDO DE α =====")
        _csv, best_alpha, best_Z = alpha_sweep(alpha_list, args, tag, MAPS_DIR, verbose=True)
        return 

    # ----------------- Pipeline Clásico (Modo por Defecto) -----------------
    
    alpha_base   = float(args.alpha_base)
    alpha_visual = float(args.alpha_visual)
    
    if args.alpha_seed is None:
        alpha_seed = alpha_visual
    else:
        alpha_seed = float(args.alpha_seed)

    # --- 1) Solomon Base (Solo Semilla) ---
    print("\n[INFO] Generando semilla Solomon Base...")
    routes_sol_base, _ = solomon_I1(alpha_comp_for_seed=0.0)
    chk_sol_base = check_constraints(routes_sol_base, alpha_base, None, None)

    # ==============================================================================
    # CALIBRACIÓN UNIFICADA (IGUAL QUE EN BARRIDO)
    # ==============================================================================
    print("\n[AUTO-FC] Calibrando factores con ALNS Base (alpha=0)...")
    
    # Ejecutamos ALNS Base SIEMPRE para tener la referencia correcta
    # (Incluso si el usuario pidió --no-alns, necesitamos esto para calibrar FCs correctamente,
    #  o bien aceptamos calibrar con Solomon si no hay ALNS, pero eso genera la inconsistencia).
    
    if not args.no_alns:
        # Ejecutamos ALNS Base real
        routes_alns_base, _, _ = alns(
            routes_base=routes_sol_base,
            iters=args.iters, q_frac=(args.qmin, args.qmax),
            temp0=args.temp0, cooling=args.cooling, patience=args.patience, T_min=args.Tmin,
            seed=args.seed, alpha=0.0, alpha_insertion=0.0,
            fcs_vis=None, lambdas_vis=None
        )
        chk_alns_base = check_constraints(routes_alns_base, alpha_base, None, None)
        
        # Usamos ALNS para calibrar (La forma correcta)
        base_routes_for_calib = routes_alns_base
    else:
        # Fallback: Si no hay ALNS, usamos Solomon (Inconsistente pero inevitable sin ALNS)
        routes_alns_base = []
        chk_alns_base = {'violations': {}, 'Z': float('nan')}
        base_routes_for_calib = routes_sol_base

    # Calculamos factores
    c_base_val = solution_oper_cost(base_routes_for_calib)
    kpis_base_val = compute_visual_kpis(base_routes_for_calib)
    
    
    FCs_av = calculate_dynamic_fcs(c_base_val, kpis_base_val)
    # ==============================================================================

    # --- 3) Solomon Visual ---
    print(f"\n[INFO] Generando semilla Visual con α={alpha_visual} (seed strength={alpha_seed})...")
    
    # --- CORRECCIÓN: Reiniciar semilla aquí también ---
    # Esto borra el efecto de la calibración previa y asegura que Solomon
    # genere exactamente la misma ruta que en el barrido.
    random.seed(args.seed)
    np.random.seed(args.seed)
    # --------------------------------------------------

    routes_sol_vis, _ = solomon_I1(alpha_comp_for_seed=alpha_seed)
    
    # AQUÍ SÍ pasamos FCs...
    chk_sol_vis = check_constraints(routes_sol_vis, alpha_visual, FCs_av, LAMBDA_VIS_DEFAULT)

    # --- 4) ALNS Visual ---
    routes_alns_vis = []
    chk_alns_vis = {'violations': {}, 'Z': float('nan')}

    if not args.no_alns:
        print(f"\n[INFO] Iniciando ALNS visual (α={alpha_visual}) con optimizador VISUAL COMPLETO.")
        
        routes_alns_vis, Z_alns_vis, _ = alns(
            routes_base=routes_sol_vis,
            iters=args.iters, q_frac=(args.qmin, args.qmax),
            temp0=args.temp0, cooling=args.cooling, patience=args.patience, T_min=args.Tmin,
            seed=args.seed, alpha=alpha_visual, alpha_insertion=alpha_visual,
            fcs_vis=FCs_av, lambdas_vis=LAMBDA_VIS_DEFAULT
        )
        chk_alns_vis = check_constraints(routes_alns_vis, alpha_visual, FCs_av, LAMBDA_VIS_DEFAULT)

    # --------- Tabla de Resultados Unificada ----------
    print("\n===== RESULTADOS FINALES (Operativo + Atractivo Visual) =====")
    print(f"[INFO] Usando Factores de Corrección Manuales: {FCs_av}")
    
    print("Escenario                              | Veh | Dist (m) | Operativo | Tiempo   | Makespan  | Compac(km) | InterC | IntraC |  CH  |  Balance |    Z_av(α,λ)")
    
    _print_unified_row(f"Solomon α={alpha_base}", routes_sol_base, alpha_base)
    if not args.no_alns:
        _print_unified_row(f"ALNS    α={alpha_base}", routes_alns_base, alpha_base)
    _print_unified_row(f"Solomon α={alpha_visual}", routes_sol_vis, alpha_visual)
    if not args.no_alns:
        _print_unified_row(f"ALNS    α={alpha_visual} (Full Visual)", routes_alns_vis, alpha_visual)

    # Resumen verificador
    if args.verbose and not args.no_verify:
        print("\n===== VERIFICADOR DE RESTRICCIONES (Z simple/visual según caso) =====")
        def summarize_checks(name, chk):
            viols = {k:v for k,v in chk['violations'].items() if v is not None}
            if not viols:
                print(f"[OK] {name}: restricciones satisfechas. Z={chk['Z']:.2f}")
            else:
                print(f"[WARN] {name}: violaciones -> {list(viols.keys())}")
        summarize_checks(f"Solomon α={alpha_base}",  chk_sol_base)
        if not args.no_alns: summarize_checks(f"ALNS α={alpha_base}", chk_alns_base)
        summarize_checks(f"Solomon α={alpha_visual}", chk_sol_vis)
        if not args.no_alns: summarize_checks(f"ALNS α={alpha_visual}", chk_alns_vis)

    # ----------------- Guardar resumen JSON -----------------
    if args.save_summary:
        rows_sum = []
        rows_sum.append(_summary_of_routes("Solomon_base", routes_sol_base, alpha_base, LAMBDA_VIS_DEFAULT, FCs_av))
        if not args.no_alns:
            rows_sum.append(_summary_of_routes("ALNS_base", routes_alns_base, alpha_base, LAMBDA_VIS_DEFAULT, FCs_av))
        rows_sum.append(_summary_of_routes("Solomon_visual", routes_sol_vis, alpha_visual, LAMBDA_VIS_DEFAULT, FCs_av))
        if not args.no_alns:
            rows_sum.append(_summary_of_routes("ALNS_visual", routes_alns_vis, alpha_visual, LAMBDA_VIS_DEFAULT, FCs_av))
        summary_path = os.path.join(MAPS_DIR, f"run_summary_{tag}.json")
        meta = {
            "tag": tag, "data_dir": os.path.abspath(DATA_DIR),
            "seed": args.seed, "iters": args.iters,
            "alpha_base": alpha_base, "alpha_visual": alpha_visual,
        }
        save_summary_json(summary_path, meta, rows_sum)

    # ----------------- Export CSV único -----------------
    if args.export_csv:
        rows = []
        
        def add_rows(scenario_name, routes):
            # Recorremos cada vehículo (k es el correlativo 1, 2, 3...)
            for k, val in enumerate(routes, start=1):
                r = val[0]      # La ruta (lista de nodos)
                T = val[1]      # Los tiempos
                cap = val[2]    # La capacidad asignada
                
                # Recorremos cada paso (step) dentro de la ruta
                for idx, node in enumerate(r):
                    # Calculamos tiempo de llegada (si existe)
                    arr_time = int(T[idx]) if (T is not None and idx < len(T)) else 0
                    
                    rows.append({
                        "scenario": scenario_name,
                        "vehicle": k,                 # El número 1, 2, 3...
                        "step": idx,                  # El paso 0, 1, 2...
                        "node": node,                 # ID del nodo
                        "lat": coords[node][0],       # Latitud
                        "lon": coords[node][1],       # Longitud
                        "arrival_time": arr_time,     # Segundos desde media noche
                        "service": int(service[node]),# Tiempo de servicio
                        "capacity": float(cap)        # Capacidad del camión
                    })

        # Agregamos los escenarios que se hayan corrido
        add_rows(f"Solomon_a{alpha_base}", routes_sol_base)
        
        if not args.no_alns: 
            add_rows(f"ALNS_a{alpha_base}", routes_alns_base)
        
        # Si corriste el visual, agregarlo también
        if alpha_visual > 0:
             add_rows(f"Solomon_a{alpha_visual}", routes_sol_vis)
             if not args.no_alns: 
                 add_rows(f"ALNS_a{alpha_visual}", routes_alns_vis)

        # Guardar archivo
        out_csv = os.path.join(DATA_DIR, f"routes_export_{tag}.csv")
        # Especificamos el orden exacto de columnas que pediste
        cols = ["scenario", "vehicle", "step", "node", "lat", "lon", "arrival_time", "service", "capacity"]
        pd.DataFrame(rows)[cols].to_csv(out_csv, index=False)
        
        if args.verbose: 
            print(f"[INFO] CSV guardado exitosamente en: {out_csv}")

    # ----------------- Mapas -----------------
    if not args.no_maps:
        t_tag = now_tag(); dep_xy = (depot_lat, depot_lon)
        print("\n===== GENERANDO MAPAS =====")
        map_solution_standard(routes_sol_base, os.path.join(MAPS_DIR, f"routes_map_solomon_base_{t_tag}.html"),
                              title=f"Solomon α={alpha_base}", theme=args.theme, palette=args.palette, depot_coords=dep_xy, coords=coords)
        if not args.no_alns:
            map_solution_standard(routes_alns_base, os.path.join(MAPS_DIR, f"routes_map_alns_base_{t_tag}.html"),
                                  title=f"ALNS α={alpha_base}", theme=args.theme, palette=args.palette, depot_coords=dep_xy, coords=coords)
        map_solution_standard(routes_sol_vis, os.path.join(MAPS_DIR, f"routes_map_solomon_visual_{t_tag}.html"),
                              title=f"Solomon α={alpha_visual}", theme=args.theme, palette=args.palette, depot_coords=dep_xy, coords=coords)
        if not args.no_alns:
            map_solution_standard(routes_alns_vis, os.path.join(MAPS_DIR, f"routes_map_alns_visual_{t_tag}.html"),
                                  title=f"ALNS α={alpha_visual}", theme=args.theme, palette=args.palette, depot_coords=dep_xy, coords=coords)

# ----------------- Punto de Entrada -----------------
if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print("[ERROR] No se encontró un archivo CSV requerido:", e)
        sys.exit(1)
    except Exception as e:
        print("[ERROR] Ocurrió un problema durante la ejecución:", repr(e))
        sys.exit(1)