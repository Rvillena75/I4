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
    ap.add_argument("--iters", type=int, default=20, help="Iteraciones ALNS")
    ap.add_argument("--seed", type=int, default=999, help="Semilla aleatoria")
    ap.add_argument("--qmin", type=float, default=0.10, help="Fracción mínima de nodos a remover")
    ap.add_argument("--qmax", type=float, default=0.35, help="Fracción máxima de nodos a remover")
    ap.add_argument("--temp0", type=float, default=1, help="Temperatura inicial")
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
        
        # Icono del Depósito
        depot_icon_color = "black" if theme.lower().startswith("light") else "lightgray"
        folium.Marker([dep_lat, dep_lon], tooltip="Depósito",
                      icon=folium.Icon(color=depot_icon_color, icon="home", prefix="fa")).add_to(m)

        colors = get_palette(palette, n=len(routes))
        for idx,(r,_,_) in enumerate(routes):
            # === CAMBIO CLAVE: Cortar el depósito ===
            # r es [0, cliente_A, cliente_B, 0].
            # r[1:-1] es [cliente_A, cliente_B].
            route_clients_only = r[1:-1] 
            
            if not route_clients_only: continue # Si la ruta está vacía (solo 0->0), saltar

            points = [coords[n] for n in route_clients_only]

            # 1. Dibujar líneas solo entre clientes (si hay más de 1)
            if len(points) > 1:
                folium.PolyLine(points, color=colors[idx], weight=weight, opacity=opacity,
                                tooltip=f"{title} | Veh {idx+1}").add_to(m)
            
            # 2. Dibujar puntos en cada cliente (para que se vean si están aislados)
            for node_idx in route_clients_only:
                folium.CircleMarker(
                    location=coords[node_idx],
                    radius=2, # Un poco más grandes para que se vean bien
                    color=colors[idx],
                    fill=True,
                    fill_color=colors[idx],
                    fill_opacity=1.0,
                    popup=f"Cliente {node_idx}",
                    tooltip=f"Veh {idx+1}"
                ).add_to(m)

        if show_legend:
            # ... (Tu código de leyenda se mantiene igual) ...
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

# === MODIFICACIÓN: Factores de Corrección (FC) Manuales ===
# Esta es la ÚNICA fuente de verdad para los FCs.
# Ajusta estos valores para balancear la magnitud de cada KPI.
FCs_av = (
    100,    # FC1: Vcomp (Compacidad, en KM)
    10**3,  # FC2: InterC (Cruces entre rutas)
    10**4,  # FC3: IntraC (Cruces internos)
    10**4   # FC4: CH (Solapamiento territorial)
)
# ==========================================================

# ----------------- Main -----------------
def main():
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

    Q_vec = pd.to_numeric(veh['capacity'], errors='coerce').fillna(0).astype(float).tolist()
    if not Q_vec: Q_vec = [1e12]

    # ----------------- Definición de nodos -----------------
    n_clients = len(dem)
    DEP_OUT, DEP_IN = 0, n_clients+1
    n_nodes = n_clients + 2

    coords = {DEP_OUT:(depot_lat,depot_lon), DEP_IN:(depot_lat,depot_lon)}
    for i,(la,lo) in enumerate(zip(dem['latitude'], dem['longitude']), start=1):
        coords[i] = (float(la), float(lo))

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
        M = np.zeros((n_nodes, n_nodes), dtype=float)
        rev = {coords[i]: i for i in coords}
        for _,r in df.iterrows():
            try:
                o=(float(r[olat]), float(r[olon])); d=(float(r[dlat]), float(r[dlon]))
                i=rev.get(o); j=rev.get(d)
                if i is None or j is None: continue
                M[i,j]=float(r[val_col])
            except:
                continue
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

# ----------------- Utilidades de horarios y métricas -----------------
    def compute_schedule(route: List[int]) -> Tuple[bool, List[int]]:
        T=[0]*len(route); T[0]=a[DEP_OUT]
        for k in range(1, len(route)):
            i,j = route[k-1], route[k]
            arrive = T[k-1] + service[i] + tmat[i,j]
            T[k] = max(arrive, a[j])
            if T[k] > b[j]: return False, []
        return True, T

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

    def route_total_cost(route: List[int], cap: float, alpha=0.0):
        return route_operational_cost(route, cap) + alpha*route_compact_cost(route)

    def solution_cost(routes, alpha=0.0):
        return sum(route_total_cost(r, cap, alpha) for (r,_,cap) in routes)

    # ---- NUEVO: métricas de tiempo ----
    def route_total_time_seconds(route: List[int]) -> int:
        feas, T = compute_schedule(route)
        if not feas or not T:
            return 0
        return int(max(0, T[-1] - a[DEP_OUT]))

    def solution_total_time_seconds(routes) -> int:
        return int(sum(route_total_time_seconds(r) for (r,_,_) in routes))

    def solution_makespan_seconds(routes) -> int:
        return int(max([route_total_time_seconds(r) for (r,_,_) in routes] or [0]))

    def solution_route_balance(R):
            durations = []
            for r, _, _ in R:
                # Calculamos el horario real de esta ruta específica
                valid, T = compute_schedule(r) 
                if not valid or not T: continue
                
                # Duración = Hora Fin - Hora Inicio
                duration = T[-1] - T[0]
                durations.append(duration)
                
            if not durations: return 0.0
            # Retorna la Desviación Estándar (Standard Deviation)
            return float(np.std(durations))

    def _fmt_hhmm(ss):
        # Convertimos a entero explícitamente para evitar el error de formato
        val = int(ss)
        h = val // 3600
        m = (val % 3600) // 60
        return f"{float(ss)/3600.0:.2f}"

    # ---- NUEVO: utilidades de costo y KPIs para atractivo visual ----
    def solution_oper_cost(routes) -> float:
        return float(sum(route_operational_cost(r, cap) for (r,_,cap) in routes))

    def solution_compact_cost(routes) -> float:
        return float(sum(route_compact_cost(r) for (r,_,_) in routes))

    # Geometría básica para cruces y cascos convexos
    def _pt_from_node(i: int):
        lat, lon = coords[i]
        # Usamos (x=lon, y=lat) para la geometría en plano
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
        # Monotone chain; points: list[(x,y)]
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
        # Ray casting simple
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
        # Construimos segmentos por ruta (solo si hay al menos un cliente)
        segs_per_route = []
        for (r,_,_) in routes:
            segs = []
            for k in range(len(r)-1):
                i, j = r[k], r[k+1]
                if not (IS_CLIENT[i] or IS_CLIENT[j]):
                    continue
                p1 = _pt_from_node(i)
                p2 = _pt_from_node(j)
                segs.append((i, j, p1, p2))
            segs_per_route.append(segs)

        # InterC: pares de segmentos entre rutas distintas
        interC = 0
        K = len(segs_per_route)
        for k in range(K):
            for l in range(k+1, K):
                for (i1,j1,p1,q1) in segs_per_route[k]:
                    for (i2,j2,p2,q2) in segs_per_route[l]:
                        if segments_intersect(p1,q1,p2,q2):
                            interC += 1

        # IntraC: segmentos dentro de la misma ruta, no adyacentes ni compartiendo nodo
        intraC = 0
        for segs in segs_per_route:
            m = len(segs)
            for s in range(m):
                i1,j1,p1,q1 = segs[s]
                for t in range(s+1, m):
                    i2,j2,p2,q2 = segs[t]
                    # si comparten nodo, son adyacentes o coincidentes -> no se cuentan
                    if len({i1,j1,i2,j2}) < 4:
                        continue
                    if segments_intersect(p1,q1,p2,q2):
                        intraC += 1
        return float(interC), float(intraC)

    def compute_CH(routes):
        # 1) Construir cascos convexos por vehículo
        hulls = []
        for r, _, _ in routes:  # Corregido: sintaxis correcta para desempaquetar
            clients = [n for n in r if IS_CLIENT[n]]
            if len(clients) < 3:
                continue
            pts = [_pt_from_node(i) for i in clients]
            hull = convex_hull(pts)
            if len(hull) >= 3:
                hulls.append(hull)
        
        if not hulls:
            return 0.0

        # 2) Clientes que caen en >=2 cascos (Solapamiento de Nodos)
        overlapped_clients = 0
        for i in range(1, n_clients+1):
            pt = _pt_from_node(i)
            c = 0
            for hull in hulls:
                if point_in_polygon(pt, hull):
                    c += 1
            if c >= 2:
                overlapped_clients += 1

        # 3) Intersección entre cascos (Solapamiento de Áreas)
        overlapped_hulls = 0
        H = len(hulls)
        for a in range(H):
            for b in range(a+1, H):
                hull1 = hulls[a]
                hull2 = hulls[b]
                intersects = False

                # 3a) Cruce de bordes (Edge-Edge)
                # Si un borde de un casco corta al borde del otro
                for i in range(len(hull1)):
                    p1 = hull1[i]
                    q1 = hull1[(i+1) % len(hull1)]
                    for j in range(len(hull2)):
                        p2 = hull2[j]
                        q2 = hull2[(j+1) % len(hull2)]
                        if segments_intersect(p1, q1, p2, q2):
                            intersects = True
                            break
                    if intersects:
                        break

                # 3b) Contención (Uno dentro del otro)
                # Si no se cruzan los bordes, verificamos si uno está totalmente dentro del otro
                if not intersects:
                    # Basta con chequear si el primer punto de uno está dentro del otro
                    if point_in_polygon(hull1[0], hull2) or point_in_polygon(hull2[0], hull1):
                        intersects = True

                if intersects:
                    overlapped_hulls += 1

        # 4) Retornar la suma ponderada o simple
        # Sumamos ambos problemas: clientes compartidos + zonas invadidas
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
        
        # REPARACIÓN: Eliminadas las 4 líneas hardcodeadas. 
        # Esta función ahora usa los FCs que se le pasan como parámetro.
        
        Vesc = (l1*f1*Vc +
                l2*f2*interC +
                l3*f3*intraC +
                l4*f4*CHv)
        Z_av = (1.0 - alpha) * C_oper + alpha * Vesc
        return Z_av, Vesc

    # MODELO SIMPLE: Z = (1-α)*C + α*V  (C=operativo, V=compacidad)
    # Usado por Solomon y el verificador por ser rápido.
    def model_objective(routes, alpha):
        C = sum(route_operational_cost(r, cap) for r,_,cap in routes)
        V = sum(route_compact_cost(r) for r,_,_ in routes)
        return (1.0 - alpha) * C + alpha * V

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
        for k,(r,_,_) in enumerate(routes):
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
        for k,(r,_,_) in enumerate(routes):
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

    def check_constraints(routes, alpha):
        if args.no_verify:
            return {'violations': {}, 'Z': model_objective(routes, alpha)}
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
        for k,(r,_,cap_k) in enumerate(routes):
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
        
        # NOTA: check_constraints siempre reportará el Z del MODELO SIMPLE.
        rep['Z'] = model_objective(routes, alpha)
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

    def solomon_I1(alpha_comp_for_seed=0.0):
        d0 = {u: dist[DEP_OUT,u] for u in range(1,n_clients+1)}
        unassigned=set(range(1,n_clients+1))
        routes=[]; veh_caps=Q_vec.copy()

        while unassigned and veh_caps:
            cap_lim = veh_caps.pop(0)
            feasibles = [u for u in unassigned if demand[u]<=cap_lim and compute_schedule([DEP_OUT,u,DEP_IN])[0]]
            if not feasibles: continue
            seed = max(feasibles, key=lambda u: d0[u])
            r=[DEP_OUT, seed, DEP_IN]; _, T_r = compute_schedule(r)
            cap_used = demand[seed]; unassigned.remove(seed)
            while True:
                cand=[]
                for u in list(unassigned):
                    ok,pos,score,Tn = best_insertion_for(r, T_r, u, cap_used, cap_lim, alpha_comp=alpha_comp_for_seed)
                    if ok: cand.append((u,pos,score,Tn))
                if not cand: break
                u,pos,_,Tn = max(cand, key=lambda x: LAMBDA_I1*d0[x[0]] - x[2])
                r = r[:pos]+[u]+r[pos:]; T_r = Tn
                cap_used += demand[u]; unassigned.remove(u)
            routes.append((r, T_r, cap_lim))
        if unassigned and args.verbose:
            print(f"[WARN] Sin vehículos; faltan {len(unassigned)} clientes.")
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
        for (r, T, cap) in routes_base:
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
        """
        Repara la solución insertando clientes basado en la heurística "regret" (arrepentimiento).
        Inserta primero al cliente que más "lamentaría" no ser insertado en su mejor posición.
        """
        remain = removed[:]
        
        while remain:
            regret_list = [] # Almacena (cliente_u, arrepentimiento, mejor_insercion_data)
            
            # 1. Calcular costos y arrepentimiento para TODOS los clientes restantes
            for u in remain:
                insert_costs = [] # Almacena (costo_dZ, rc_idx, pos, Tn, dDist, dComp)
                
                # Encuentra el costo de inserción en TODAS las rutas posibles
                for ri, rc in enumerate(caches):
                    ok, pos, dZ, Tn, dDist, dComp = best_insertion_cached(rc, u, alpha_comp=alpha)
                    if ok:
                        insert_costs.append((dZ, ri, pos, Tn, dDist, dComp))
                
                if not insert_costs:
                    continue # Este cliente no puede ser insertado en ningún lado
                
                # Ordena las inserciones de mejor a peor (menor costo primero)
                insert_costs.sort(key=lambda x: x[0])
                
                best_insert = insert_costs[0]
                
                # 2. Calcular Arrepentimiento (Regret Score)
                regret_score = 0.0
                if len(insert_costs) > 1:
                    # Compara las 'k_regret' mejores opciones
                    for i in range(1, min(k_regret, len(insert_costs))):
                        regret_score += (insert_costs[i][0] - best_insert[0])
                else:
                    # Si solo hay UN lugar donde puede ir, es infinitamente urgente
                    regret_score = float('inf') 
                    
                regret_list.append((u, regret_score, best_insert))
            
            if not regret_list:
                # No se pudo insertar a nadie, la reparación falló
                return None 

            # 3. Insertar al cliente con MÁXIMO arrepentimiento
            regret_list.sort(key=lambda x: x[1], reverse=True) # Ordena por regret_score, descendente
            
            u_to_insert, score, best_data = regret_list[0]
            
            # Desempacar y realizar la mejor inserción para ese cliente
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

    def worst_removal(caches: List[RouteCache], q: int, alpha: float):
            """
            Encuentra y retorna los 'q' clientes "peores" (más caros)
            de la solución actual.
            """
            candidates = [] # Almacena (costo_ponderado_cliente, cliente)
            
            for rc in caches:
                for k in range(1, len(rc.nodes) - 1): # Itera solo sobre clientes
                    u = rc.nodes[k]
                    i = rc.nodes[k-1]
                    j = rc.nodes[k+1]
                    
                    # Calcula el "costo" de tener a 'u' en esta posición
                    
                    # Costo de distancia (cuánto añade 'u' a la distancia)
                    cost_dist = dist[i, u] + dist[u, j] - dist[i, j]
                    
                    # Costo de compacidad (cuánto añade 'u' a la compacidad de la ruta)
                    # (rc.mask ya tiene a 'u' incluido)
                    rc.mask[u] = False # Simula quitarlo temporalmente
                    cost_comp = float(np.sum(euclid[u, rc.mask]))
                    rc.mask[u] = True # Lo vuelve a poner
                    
                    # Costo total ponderado (simple) de este cliente
                    total_cost_u = (1.0 - alpha) * (beta * cost_dist) + (alpha * cost_comp)
                    
                    candidates.append((total_cost_u, u))
            
            # Ordena por costo, descendente (el más caro es el peor)
            candidates.sort(key=lambda x: x[0], reverse=True)
            
            # Selecciona los 'q' peores clientes únicos
            to_remove_set = set()
            for cost, u in candidates:
                if u not in to_remove_set:
                    to_remove_set.add(u)
                    if len(to_remove_set) >= q:
                        break
            
            return list(to_remove_set)

    def alns(routes_base,
             iters=2000, q_frac=(0.1,0.4),
             temp0=1.0, cooling=0.999,
             patience=600, T_min=1e-5,
             seed=42, alpha=0.0, alpha_insertion=None,
             fcs_vis=None, lambdas_vis=None): # REPARACIÓN: Default es None
        
        # Esta función helper calculará el costo COMPLETO (y lento) de la solución
        # Se usará para aceptar/rechazar soluciones en el bucle de ALNS
        
        def calculate_full_solution_cost(current_caches, alpha_val, fcs, lambdas):
            """
            Calcula el costo de la solución.
            Si fcs y lambdas no se proveen, usa el modelo simple (rápido).
            Si se proveen, usa el modelo visual completo (lento).
            """
            if fcs is None or lambdas is None:
                # Fallback al modelo simple (C_op + V_comp)
                # Usado para el caso base (alpha=0)
                return sum(rc.total_cost(alpha_val) for rc in current_caches)
            
            # Usar el modelo visual completo (lento)
            # Reconstruir 'routes' desde 'caches' para usar las funciones de KPI
            routes_for_kpi = [(rc.nodes, rc.T, rc.cap_lim) for rc in current_caches]
            
            C_op = solution_oper_cost(routes_for_kpi)
            kpis = compute_visual_kpis(routes_for_kpi) # (Vc, interC, intraC, CHv)
            
            # Calcular el Z_av usando la fórmula completa del PDF
            Z_av, _ = visual_objective(C_op, kpis, alpha_val, lambdas, fcs)
            return Z_av
        
        # --- Fin de la función helper ---

        if alpha_insertion is None: alpha_insertion = alpha
        random.seed(seed)

        base_caches = make_caches(routes_base)
        if base_caches is None:
            Z_base = calculate_full_solution_cost(base_caches, alpha, fcs_vis, lambdas_vis)
            return routes_base, Z_base, dict(iters_done=0, stop_reason="seed infeasible")

        best_caches = clone_caches(base_caches)
        curr_caches = clone_caches(base_caches)
        
        # Usar la función de costo completa para Z inicial
        best_cost = calculate_full_solution_cost(best_caches, alpha, fcs_vis, lambdas_vis)
        curr_cost = best_cost

        nC=n_clients
        q_min=max(1,int(q_frac[0]*nC)); q_max=max(q_min,int(q_frac[1]*nC))
        T=temp0; last_best_it=0; accepted=0; improvements=0; it_done=0
        stop_reason=f"iters={iters}"

        pbar = tqdm(total=iters, disable=not args.progress, desc=f"ALNS α={alpha}")
        try:
            for it in range(1,iters+1):
                it_done=it
                if T<=T_min: stop_reason=f"T_min alcanzada"; break
                if (it-last_best_it)>=patience:
                    stop_reason=f"patience alcanzada (sin mejora)"; break

                R_list = [rc.nodes[:] for rc in curr_caches]
                allpos=[]
                for ri,r in enumerate(R_list):
                    for k in range(1,len(r)-1):
                        allpos.append((ri,k,r[k]))
                if not allpos:
                    pbar.update(1); continue

                q = random.randint(q_min, q_max)

                # --- INICIO DE MODIFICACIÓN: Selección de Operador de Destrucción ---
                destroy_operators = [
                    "random_removal", 
                    "shaw_removal", 
                    "worst_removal" # <-- Añadida la nueva opción
                ]
                op_choice = random.choice(destroy_operators)

                work = clone_caches(curr_caches)
                all_clients_in_routes = [u for rc in work for u in rc.nodes if IS_CLIENT[u]]
                 
                if not all_clients_in_routes:
                    pbar.update(1); continue

                q = min(q, len(all_clients_in_routes)) # Asegura que q no sea más grande que los clientes

                if op_choice == "random_removal":
                    to_remove = random.sample(all_clients_in_routes, q)

                elif op_choice == "shaw_removal":
                    to_remove = shaw_selection(all_clients_in_routes, q)

                elif op_choice == "worst_removal":
                    # Llamamos a la nueva función de worst_removal
                    to_remove = worst_removal(work, q, alpha=alpha_insertion)
                # --- FIN DE MODIFICACIÓN DE DESTRUCCIÓN ---

                removed=[]
                infeas=False
                # ... (la lógica para eliminar clientes de 'work' sigue aquí, no cambia) ...
                for u in to_remove:
                    found=False
                    for rc in work:
                        if u in rc.nodes:
                            k = rc.nodes.index(u)
                            if 0 < k < len(rc.nodes)-1:
                                i, j = rc.nodes[k-1], rc.nodes[k+1]
                                rc.dist += dist[i, j] - dist[i, u] - dist[u, j]
                                sum_u = float(np.sum(euclid[u, rc.mask])) if np.any(rc.mask) else 0.0
                                rc.comp -= sum_u
                                rc.load -= demand[u]
                                del rc.nodes[k]
                                feas, Tn = compute_schedule(rc.nodes)
                                if not feas:
                                    infeas=True
                                    break
                                rc.T = Tn
                                rc.mask[:] = False
                                clients_now = [n for n in rc.nodes if IS_CLIENT[n]]
                                if clients_now:
                                    rc.mask[np.array(clients_now, dtype=int)] = True
                                removed.append(u)
                                found=True
                                break
                        if infeas: break
                    if not found:
                        continue

                if infeas or not removed:
                    T *= cooling; pbar.update(1); continue

                # --- INICIO DE MODIFICACIÓN: Llamar a Regret Repair ---
                repaired = regret_repair(work, removed, alpha=alpha_insertion, k_regret=3)
                # --- FIN DE MODIFICACIÓN ---
                if repaired is None:
                    T *= cooling; pbar.update(1); continue

                # La ACEPTACIÓN se basa en el costo COMPLETO (lento)
                cand_cost = calculate_full_solution_cost(repaired, alpha, fcs_vis, lambdas_vis)
                
                accept = cand_cost <= curr_cost or random.random() < math.exp((curr_cost - cand_cost)/max(1e-9,T))
                if accept:
                    accepted += 1
                    curr_caches = repaired
                    if cand_cost < curr_cost - 1e-9: improvements += 1
                    curr_cost = cand_cost
                    if cand_cost < best_cost - 1e-9:
                        best_cost = cand_cost
                        best_caches = clone_caches(repaired)
                        last_best_it = it
                T *= cooling

                if HAS_TQDM and args.progress:
                    pbar.set_postfix(best=f"{best_cost:,.0f}", T=f"{T:.3g}", acc=accepted)
                pbar.update(1)
        finally:
            pbar.close()

        best_routes = [(rc.nodes, rc.T, rc.cap_lim) for rc in best_caches]
        return best_routes, best_cost, dict(iters_done=it_done, stop_reason=stop_reason,
                                            best_iter=last_best_it, accepted=accepted, improvements=improvements)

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
        
        # 1. Generar semilla (rápido, modelo simple)
        routes_seed, _ = solomon_I1(alpha_comp_for_seed=alpha_value)
        
        if do_alns:
            # 2. Optimizar con ALNS (lento, modelo completo)
            # Si alpha es 0.0, pasamos None para usar el modelo simple (más rápido)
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
            # Si no hay ALNS, solo tenemos la solución de Solomon
            routes_use = routes_seed
            # Calculamos el Z_av de la solución de Solomon para reportarlo
            C_op = solution_oper_cost(routes_use)
            kpis = compute_visual_kpis(routes_use)
            Z_av, _ = visual_objective(C_op, kpis, alpha_value, LAMBDA_VIS_DEFAULT, FCs_av)

        # REPARACIÓN: Calcular todos los KPIs para el log
        kpis_final = compute_visual_kpis(routes_use)
        
        # Desempaquetamos los 4 valores (Incluyendo CHv)
        Vc, interC, intraC, CHv = kpis_final 
        C_op_final = solution_oper_cost(routes_use)

        # --- Calcular Vesc explícitamente ---
        Z_av_final, Vesc_final = visual_objective(
            C_op_final, kpis_final, alpha_value, LAMBDA_VIS_DEFAULT, FCs_av
        )
        
        # --- NUEVO: Calcular Balance de Ruta ---
        balance_val = solution_route_balance(routes_use)
        # -------------------------------------

        res = {
            "alpha": alpha_value,
            "vehicles": len(routes_use),
            "distance_m": sum(route_distance(r) for r,_,_ in routes_use),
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
        rows=[]
        best_alpha=None
        best_Z=float("inf")
        
        # REPARACIÓN: Se imprime una cabecera completa para el log del barrido
        if verbose:
            print("[SWEEP] α      | Veh | Operativo | Compac(km) | InterC | IntraC |   CH |  Balance |    Z_av(α,λ)")
            print("[SWEEP] " + "-"*116)

        for a_val in alpha_list:
            routes, Z, res = run_for_alpha(
                alpha_value=a_val,
                iters=args.iters, qmin=args.qmin, qmax=args.qmax,
                temp0=args.temp0, cooling=args.cooling,
                patience=args.patience, Tmin=args.Tmin,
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

                # baseline en α=0 si existe; sino primera fila
                base_idx = int(df.index[df["alpha"] == 0][0]) if (df["alpha"] == 0).any() else 0
                oper0 = oper[base_idx]
                vesc0 = vesc[base_idx]
                
                # Evitar división por cero si el costo base o compacidad es 0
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
        C_op = float(sum(route_operational_cost(r, cap) for r,_,cap in routes))
        Vc, interC, intraC, CHv = compute_visual_kpis(routes)
        Z_av, Vesc = visual_objective(C_op, (Vc, interC, intraC, CHv), alpha, lambdas_vis, FCs_vis)
        return {
            "name": name,
            "alpha": float(alpha),
            "vehicles": int(len(routes)),
            "distance_m": float(sum(route_distance(r) for r,_,_ in routes)),
            "oper_cost": C_op,
            "compact_cost": float(sum(route_compact_cost(r) for r,_,_ in routes)),
            "total_time_s": int(solution_total_time_seconds(routes)),
            "makespan_s": int(solution_makespan_seconds(routes)),
            "InterC": float(interC),
            "IntraC": float(intraC),
            "CH": float(CHv),
            "Z_visual": float(Z_av),
            "Vesc": float(Vesc),
            "Z_model": float(model_objective(routes, alpha)), # El Z_model (simple)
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
        # La tabla de replay muestra Z(Modelo) o Z(Visual)
        print("Escenario                     | Veh | Dist (m) | Operativo | Compac  | Tiempo   | Makespan  | Z(Reporte)")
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
        print("Escenario                     | Veh | Dist (m) | Operativo | Compac  | Tiempo   | Makespan  | Z(Modelo)")
        for sc, routes in scenarios.items():
            a_val = alpha_from_name(sc)
            fixed=[]
            for (r, _T, cap) in routes:
                feas, T = compute_schedule(r)
                if not feas:
                    T = None
                fixed.append((r, T, cap))
            Z = model_objective(fixed, alpha=a_val) # Usa el modelo simple
            dist_total = sum(route_distance(r) for r,_,_ in fixed)
            oper_total = sum(route_operational_cost(r, cap) for r,_,cap in fixed)
            comp_total = sum(route_compact_cost(r) for r,_,_ in fixed)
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
    
    # Esta función crea la tabla de resumen final.
    def _print_unified_row(label, routes, alpha):
        if not routes: print(f"{label:<28} | ---"); return
        veh_count = len(routes)
        dist_m = sum(route_distance(r) for r,_,_ in routes)
        C_op = solution_oper_cost(routes)
        time_s = solution_total_time_seconds(routes)
        make_s = solution_makespan_seconds(routes)
        
        # --- NUEVO: Calcular Balance ---
        bal_s = solution_route_balance(routes)
        
        kpis = compute_visual_kpis(routes)
        Vc, interC, intraC, CHv = kpis # Desempaquetamos 4 (CH incluido)
        
        Z_av, _ = visual_objective(C_op, kpis, alpha, LAMBDA_VIS_DEFAULT, FCs_av)
        
        # Agregamos _fmt_hhmm(bal_s) al print
        print(("{:<28} | {:>3} | {:>8,.0f} | {:>10,.0f} | {:>8} | {:>9} | {:>10,.0f} | {:>6,.0f} | {:>6,.0f} | {:>4,.0f} | {:>8} | {:>12,.0f}").format(
            label, veh_count, dist_m, C_op, _fmt_hhmm(time_s), _fmt_hhmm(make_s), 
            Vc, interC, intraC, CHv, _fmt_hhmm(bal_s), Z_av))
    
    # ----------------- Lógica de Ejecución Principal -----------------

    if args.replay_csv:
        replay_from_routes_csv(args.replay_csv, theme=args.theme, palette=args.palette,
                               make_maps=not args.no_maps, maps_dir=MAPS_DIR)
        return

    # MODO α ÚNICO
    if args.alpha_one is not None:
        a1 = float(args.alpha_one)
        print(f"\n===== EJECUCIÓN ÚNICA (α={a1}) =====")
        
        routes_sol, _ = solomon_I1(alpha_comp_for_seed=a1)
        
        if not args.no_alns:
            print(f"[INFO] Iniciando ALNS (α={a1}) usando el optimizador de ATRACTIVO VISUAL COMPLETO.")
            
            # REPARACIÓN: alpha_one ahora usa el modelo visual completo
            fcs_to_use = None if a1 == 0.0 else FCs_av
            lambdas_to_use = None if a1 == 0.0 else LAMBDA_VIS_DEFAULT

            routes_alns, Z_alns, _stats = alns(
                routes_base=routes_sol,
                iters=args.iters, q_frac=(args.qmin, args.qmax),
                temp0=args.temp0, cooling=args.cooling, patience=args.patience, T_min=args.Tmin,
                seed=args.seed, alpha=a1, alpha_insertion=a1,
                fcs_vis=fcs_to_use, lambdas_vis=lambdas_to_use # Modelo Completo
            )
        else:
            routes_alns, Z_alns = [], float("nan")

        # Imprimir la tabla de resultados unificada
        print("\n===== RESULTADOS FINALES (Operativo + Atractivo Visual) =====")
        print(f"[INFO] Usando Factores de Corrección Manuales: {FCs_av}") # Imprime tus FCs
    
        # --- NUEVO ENCABEZADO (Agregué 'Balance' antes de Z_av) ---
        print("Escenario                     | Veh | Dist (m) | Operativo | Tiempo   | Makespan  | Compac(km) | InterC | IntraC |  CH  |  Balance |    Z_av(α,λ)")
        _print_unified_row(f"Solomon α={a1}", routes_sol, a1)
        if not args.no_alns:
            _print_unified_row(f"ALNS    α={a1} (Full Visual)", routes_alns, a1)
        
        # Lógica de guardado y mapas para el modo --alpha-one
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
                for k,(r,T,cap) in enumerate(routes, start=1):
                    for idx,node in enumerate(r):
                        rows.append({
                            "scenario": scenario_name, "vehicle": int(k), "step": int(idx), "node": int(node),
                            "lat": float(coords[node][0]), "lon": float(coords[node][1]),
                            "arrival_time": None if (T is None or idx>=len(T)) else int(T[idx]),
                            "service": 0 if node in (DEP_OUT,DEP_IN) else int(service[node]),
                            "capacity": float(cap),
                        })
            add_rows(f"Solomon_a{a1}", routes_sol)
            if not args.no_alns: add_rows(f"ALNS_a{a1}", routes_alns)
            out_csv = os.path.join(DATA_DIR, f"routes_all_one_{tag}.csv")
            pd.DataFrame(rows).to_csv(out_csv, index=False)

        if not args.no_maps:
            t = now_tag(); dep_xy = (depot_lat, depot_lon)
            print("\n===== GENERANDO MAPAS =====")
            map_solution_standard(
                routes_sol, os.path.join(MAPS_DIR, f"routes_map_solomon_a{a1}_{t}.html"),
                title=f"Solomon α={a1}", theme=args.theme, palette=args.palette,
                depot_coords=dep_xy, coords=coords
            )
            if not args.no_alns:
                map_solution_standard(
                    routes_alns, os.path.join(MAPS_DIR, f"routes_map_alns_a{a1}_{t}.html"),
                    title=f"ALNS α={a1}", theme=args.theme, palette=args.palette,
                    depot_coords=dep_xy, coords=coords
                )
        return # Fin del modo --alpha-one

    # Si se pide barrido de α
    alpha_list = parse_alpha_grid(args.alpha_grid)
    if alpha_list:
        print("\n===== BARRIDO DE α =====")
        _csv, best_alpha, best_Z = alpha_sweep(alpha_list, args, tag, MAPS_DIR, verbose=True)
        return # Fin del modo --alpha-grid

    # Si no se usó --alpha-grid o --alpha-one, se ejecuta el pipeline clásico
    
    # ----------------- Pipeline Clásico (Modo por Defecto) -----------------
    
    alpha_base   = float(args.alpha_base)
    alpha_visual = float(args.alpha_visual)
    alpha_seed   = alpha_visual if args.alpha_seed is None else float(args.alpha_seed)

    # 1) Solomon α_base
    routes_sol_base, _ = solomon_I1(alpha_comp_for_seed=0.0)
    chk_sol_base = check_constraints(routes_sol_base, alpha_base)

    # 2) ALNS α_base desde (1)
    if not args.no_alns:
        routes_alns_base, Z_alns_base, _ = alns(
            routes_base=routes_sol_base,
            iters=args.iters, q_frac=(args.qmin, args.qmax),
            temp0=args.temp0, cooling=args.cooling, patience=args.patience, T_min=args.Tmin,
            seed=args.seed, alpha=alpha_base, alpha_insertion=alpha_base,
            fcs_vis=None, lambdas_vis=None # Modelo simple (porque alpha=0)
        )
        chk_alns_base = check_constraints(routes_alns_base, alpha=alpha_base)
    else:
        routes_alns_base, Z_alns_base, chk_alns_base = [], float('nan'), {'violations':{}, 'Z': float('nan')}

    # 3) Solomon α_visual (semilla usando alpha_seed)
    routes_sol_vis, _ = solomon_I1(alpha_comp_for_seed=alpha_seed)
    chk_sol_vis = check_constraints(routes_sol_vis, alpha=alpha_visual)

    # 4) ALNS α_visual desde (3)
    if not args.no_alns:
        print(f"\n[INFO] Iniciando ALNS visual (α={alpha_visual}) usando el optimizador de ATRACTIVO VISUAL COMPLETO.")
        print(f"[INFO] Factores de Corrección Manuales: FC1={FCs_av[0]}, FC2={FCs_av[1]}, FC3={FCs_av[2]}, FC4={FCs_av[3]}")
        print(f"[INFO] Lambdas: L1={LAMBDA_VIS_DEFAULT[0]}, L2={LAMBDA_VIS_DEFAULT[1]}, L3={LAMBDA_VIS_DEFAULT[2]}, L4={LAMBDA_VIS_DEFAULT[3]}")
        
        routes_alns_vis, Z_alns_vis, _ = alns(
            routes_base=routes_sol_vis,
            iters=args.iters, q_frac=(args.qmin, args.qmax),
            temp0=args.temp0, cooling=args.cooling, patience=args.patience, T_min=args.Tmin,
            seed=args.seed, alpha=alpha_visual, alpha_insertion=alpha_visual,
            fcs_vis=FCs_av, lambdas_vis=LAMBDA_VIS_DEFAULT # Modelo Completo
        )
        chk_alns_vis = check_constraints(routes_alns_vis, alpha=alpha_visual)
    else:
        routes_alns_vis, Z_alns_vis, chk_alns_vis = [], float('nan'), {'violations':{}, 'Z': float('nan')}

    # --------- Tabla de Resultados Unificada (KPIs + Z_av) ----------
    print("\n===== RESULTADOS FINALES (Operativo + Atractivo Visual) =====")
    print(f"[INFO] Usando Factores de Corrección Manuales: FC1={FCs_av[0]}, FC2={FCs_av[1]}, FC3={FCs_av[2]}, FC4={FCs_av[3]}")
    
    # Nueva cabecera de la tabla
    print("Escenario                     | Veh | Dist (m) | Operativo | Tiempo   | Makespan  | Compac(km) | InterC | IntraC |   CH  |    Z_av(α,λ)")
    
    # Rellenar la nueva tabla
    _print_unified_row(f"Solomon α={alpha_base}", routes_sol_base, alpha_base)
    if not args.no_alns:
        _print_unified_row(f"ALNS    α={alpha_base}", routes_alns_base, alpha_base)
    _print_unified_row(f"Solomon α={alpha_visual}", routes_sol_vis, alpha_visual)
    if not args.no_alns:
        _print_unified_row(f"ALNS    α={alpha_visual} (Full Visual)", routes_alns_vis, alpha_visual)

    # Resumen verificador
    if args.verbose and not args.no_verify:
        print("\n===== VERIFICADOR DE RESTRICCIONES (Z simple) =====")
        def summarize_checks(name, chk):
            viols = {k:v for k,v in chk['violations'].items() if v is not None}
            if not viols:
                print(f"[OK] {name}: restricciones satisfechas. Z(simple)={chk['Z']:.2f}")
            else:
                print(f"[WARN] {name}: violaciones -> {list(viols.keys())}")
        summarize_checks(f"Solomon α={alpha_base}",  chk_sol_base)
        if not args.no_alns: summarize_checks(f"ALNS α={alpha_base}", chk_alns_base)
        summarize_checks(f"Solomon α={alpha_visual}", chk_sol_vis)
        if not args.no_alns: summarize_checks(f"ALNS α={alpha_visual}", chk_alns_vis)

    # ----------------- Guardar resumen -----------------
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
            "qmin": args.qmin, "qmax": args.qmax, "temp0": args.temp0,
            "cooling": args.cooling, "patience": args.patience, "Tmin": args.Tmin,
            "alpha_base": alpha_base, "alpha_visual": alpha_visual, "alpha_seed": alpha_seed,
            "no_alns": bool(args.no_alns),
        }
        save_summary_json(summary_path, meta, rows_sum)

    # ----------------- Export CSV único -----------------
    if args.export_csv:
        rows=[]
        def add_rows(scenario_name, routes):
            for k,(r,T,cap) in enumerate(routes, start=1):
                for idx,node in enumerate(r):
                    rows.append({
                        "scenario": scenario_name,
                        "vehicle": int(k),
                        "step": int(idx),
                        "node": int(node),
                        "lat": float(coords[node][0]),
                        "lon": float(coords[node][1]),
                        "arrival_time": None if (T is None or idx>=len(T)) else int(T[idx]),
                        "service": 0 if node in (DEP_OUT,DEP_IN) else int(service[node]),
                        "capacity": float(cap),
                    })
        add_rows(f"Solomon_a{alpha_base}", routes_sol_base)
        if not args.no_alns: add_rows(f"ALNS_a{alpha_base}", routes_alns_base)
        add_rows(f"Solomon_a{alpha_visual}", routes_sol_vis)
        if not args.no_alns: add_rows(f"ALNS_a{alpha_visual}", routes_alns_vis)

        out_csv = os.path.join(DATA_DIR, f"routes_all_{tag}.csv")
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        if args.verbose:
            print("CSV de rutas:", out_csv)

    # ----------------- Mapas -----------------
    if not args.no_maps:
        t = now_tag()
        dep_xy = (depot_lat, depot_lon)
        print("\n===== GENERANDO MAPAS =====")
        map_solution_standard(
            routes_sol_base,
            os.path.join(MAPS_DIR, f"routes_map_solomon_base_{t}.html"),
            title=f"Solomon α={alpha_base}", theme=args.theme, palette=args.palette,
            depot_coords=dep_xy, coords=coords
        )
        if not args.no_alns:
            map_solution_standard(
                routes_alns_base,
                os.path.join(MAPS_DIR, f"routes_map_alns_base_{t}.html"),
                title=f"ALNS α={alpha_base}", theme=args.theme, palette=args.palette,
                depot_coords=dep_xy, coords=coords
            )
        map_solution_standard(
            routes_sol_vis,
            os.path.join(MAPS_DIR, f"routes_map_solomon_visual_{t}.html"),
            title=f"Solomon α={alpha_visual}", theme=args.theme, palette=args.palette,
            depot_coords=dep_xy, coords=coords
        )
        if not args.no_alns:
            map_solution_standard(
                routes_alns_vis,
                os.path.join(MAPS_DIR, f"routes_map_alns_visual_{t}.html"),
                title=f"ALNS α={alpha_visual}", theme=args.theme, palette=args.palette,
                depot_coords=dep_xy, coords=coords
            )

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