# =========================================================
# VRPTW + Atractivo Visual
# Uso:
#   python I4.py [--data-dir <carpeta>]
#     [--alpha-base 0.0] [--alpha-visual 0.1] [--alpha-seed <val>]
#     [--alpha-one <val>]
#     [--iters 2000]
#     [--export-csv] [--no-verify] [--no-alns] [--no-maps] [--verbose]
#     [--maps-dir <carpeta>] [--progress]
#     [--alpha-grid "0,0.05,0.1,0.2"] [--plot-alpha] [--grid-with-outputs]
#     [--save-summary] [--replay-summary <json>] [--replay-csv <csv>]
#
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
    ap.add_argument("--alpha-visual", type=float, default=0.1, help="Peso compacidad (visual)")
    ap.add_argument("--alpha-seed", type=float, default=None, help="α compacidad al sembrar (default: alpha-visual)")
    ap.add_argument("--alpha-one", type=float, default=None,
                    help="Si se define, ejecuta una sola vez para ese α (sin escenarios base/visual).")
    # ALNS
    ap.add_argument("--iters", type=int, default=2000, help="Iteraciones ALNS")
    ap.add_argument("--seed", type=int, default=42, help="Semilla aleatoria")
    ap.add_argument("--qmin", type=float, default=0.10, help="Fracción mínima de nodos a remover")
    ap.add_argument("--qmax", type=float, default=0.35, help="Fracción máxima de nodos a remover")
    ap.add_argument("--temp0", type=float, default=1.0, help="Temperatura inicial")
    ap.add_argument("--cooling", type=float, default=0.999, help="Factor de enfriamiento")
    ap.add_argument("--patience", type=int, default=600, help="Paciencia sin mejoras")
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
    ap.add_argument("--grid-with-outputs", action="store_true",
                    help="Con --alpha-grid, además exporta CSV, mapas y resumen por cada α")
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
        depot_icon_color = "black" if theme.lower().startswith("light") else "lightgray"
        folium.Marker([dep_lat, dep_lon], tooltip="Depósito",
                      icon=folium.Icon(color=depot_icon_color, icon="home", prefix="fa")).add_to(m)

        colors = get_palette(palette, n=len(routes))
        for idx,(r,_,_) in enumerate(routes):
            folium.PolyLine([coords[n] for n in r], color=colors[idx], weight=weight, opacity=opacity,
                            tooltip=f"{title} | Veh {idx+1}").add_to(m)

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

# ----------------- Main -----------------
def main():
    args = parse_args()

    # REPLAY desde resumen JSON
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
    beta   = float(cost.get('cost_per_meter', pd.Series([1.0])).iloc[0])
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

    # Euclidiana (m) para compacidad
    euclid = np.zeros((n_nodes, n_nodes), dtype=float)
    for i in range(1, n_clients+1):
        for j in range(1, n_clients+1):
            if i==j: continue
            euclid[i,j] = haversine_m(*coords[i], *coords[j])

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

    # ---- métricas de tiempo ----
    def route_total_time_seconds(route: List[int]) -> int:
        feas, T = compute_schedule(route)
        if not feas or not T:
            return 0
        return int(max(0, T[-1] - a[DEP_OUT]))

    def solution_total_time_seconds(routes) -> int:
        return int(sum(route_total_time_seconds(r) for (r,_,_) in routes))

    def solution_makespan_seconds(routes) -> int:
        return int(max([route_total_time_seconds(r) for (r,_,_) in routes] or [0]))

    def _fmt_hhmm(ss: int) -> str:
        h = ss // 3600
        m = (ss % 3600) // 60
        return f"{h:d}:{m:02d}"

    # MODELO: Z = (1-α)*C + α*V  (C=operativo, V=compacidad)
    USE_EUCLIDEAN_FOR_DIJ = True
    def dij_for_compact(i, j):
        if i==j or i in (DEP_OUT, DEP_IN) or j in (DEP_OUT, DEP_IN): return 0.0
        return float(euclid[i,j] if USE_EUCLIDEAN_FOR_DIJ else dist[i,j])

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

    def model_objective(routes, alpha):
        C = sum(route_operational_cost(r, cap) for r,_,cap in routes)
        V = sum(route_compact_cost(r) for r,_,_ in routes)
        return (1.0 - alpha) * C + alpha * V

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
        rep['Z'] = model_objective(routes, alpha)
        return rep

    # Solomon I1 (semilla + inserción) con α opcional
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

    # ALNS con caches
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

    def greedy_repair_fast(caches: List[RouteCache], removed: List[int], alpha: float):
        remain = removed[:]
        while remain:
            best = None
            for u in remain:
                for ri, rc in enumerate(caches):
                    ok, pos, dZ, Tn, dDist, dComp = best_insertion_cached(rc, u, alpha_comp=alpha)
                    if ok and (best is None or dZ < best[0]):
                        best = (dZ, ri, pos, Tn, u, dDist, dComp)
            if best is None:
                return None
            dZ, ri, pos, Tn, u, dDist, dComp = best
            rc = caches[ri]
            rc.nodes = rc.nodes[:pos] + [u] + rc.nodes[pos:]
            rc.T = Tn
            rc.load += demand[u]
            rc.dist += dDist
            rc.comp += dComp
            rc.mask[u] = True
            remain.remove(u)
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

    def alns(routes_base,
             iters=2000, q_frac=(0.1,0.4),
             temp0=1.0, cooling=0.999,
             patience=600, T_min=1e-5,
             seed=42, alpha=0.0, alpha_insertion=None):
        if alpha_insertion is None: alpha_insertion = alpha
        random.seed(seed)

        base_caches = make_caches(routes_base)
        if base_caches is None:
            return routes_base, solution_cost(routes_base, alpha), dict(iters_done=0, stop_reason="seed infeasible")

        best_caches = clone_caches(base_caches)
        curr_caches = clone_caches(base_caches)
        best_cost = sum(rc.total_cost(alpha) for rc in best_caches)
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

                if random.random() < 0.5:
                    rem = random.sample(allpos, min(q, len(allpos)))
                    to_remove = [u for (_ri,_k,u) in rem]
                else:
                    all_clients = [u for (_ri,_k,u) in allpos]
                    to_remove = shaw_selection(all_clients, min(q, len(all_clients)))

                work = clone_caches(curr_caches)

                removed=[]
                infeas=False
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

                repaired = greedy_repair_fast(work, removed, alpha=alpha_insertion)
                if repaired is None:
                    T *= cooling; pbar.update(1); continue

                cand_cost = sum(rc.total_cost(alpha) for rc in repaired)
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
        routes_seed, _ = solomon_I1(alpha_comp_for_seed=alpha_value)
        if do_alns:
            routes_final, Z_final, _stats = alns(
                routes_base=routes_seed,
                iters=iters, q_frac=(qmin, qmax),
                temp0=temp0, cooling=cooling, patience=patience, T_min=Tmin,
                seed=seed, alpha=alpha_value, alpha_insertion=alpha_value
            )
            routes_use = routes_final
            Z_model = model_objective(routes_final, alpha=alpha_value)
        else:
            routes_use = routes_seed
            Z_model = model_objective(routes_seed, alpha=alpha_value)

        res = {
            "alpha": alpha_value,
            "vehicles": len(routes_use),
            "distance_m": sum(route_distance(r) for r,_,_ in routes_use),
            "oper_cost": sum(route_operational_cost(r, cap) for r,_,cap in routes_use),
            "compact_cost": sum(route_compact_cost(r) for r,_,_ in routes_use),
            "total_time_s": solution_total_time_seconds(routes_use),
            "makespan_s": solution_makespan_seconds(routes_use),
            "Z_model": Z_model
        }
        return routes_use, Z_model, res

    # ---- emitir outputs por α (mapas, CSV, resumen, línea consola) ----
    def emit_outputs_for_alpha(a_val, routes, label_prefix):
        """Genera mapas, CSV y resumen para un valor de alpha dado."""
        scen = f"{label_prefix}_a{a_val}"
        # 1) Mapa
        if not args.no_maps:
            t = now_tag()
            dep_xy = (depot_lat, depot_lon)
            map_solution_standard(
                routes,
                os.path.join(MAPS_DIR, f"routes_map_{scen}_{t}.html"),
                title=f"{scen}", theme=args.theme, palette=args.palette,
                depot_coords=dep_xy, coords=coords
            )
        # 2) CSV de rutas
        rows = []
        for k, (r, T, cap) in enumerate(routes, start=1):
            for idx, node in enumerate(r):
                rows.append({
                    "scenario": scen,
                    "vehicle": int(k),
                    "step": int(idx),
                    "node": int(node),
                    "lat": float(coords[node][0]),
                    "lon": float(coords[node][1]),
                    "arrival_time": None if (T is None or idx >= len(T)) else int(T[idx]),
                    "service": 0 if node in (DEP_OUT, DEP_IN) else int(service[node]),
                    "capacity": float(cap),
                })
        out_csv_alpha = os.path.join(DATA_DIR, f"routes_all_{scen}_{tag}.csv")
        pd.DataFrame(rows).to_csv(out_csv_alpha, index=False)
        print(f"[CSV] {os.path.abspath(out_csv_alpha)}")

        # 3) Resumen JSON
        if args.save_summary:
            sumrow = _summary_of_routes(scen, routes, a_val)
            meta = {
                "tag": tag, "data_dir": os.path.abspath(DATA_DIR),
                "seed": args.seed, "iters": args.iters,
                "qmin": args.qmin, "qmax": args.qmax, "temp0": args.temp0,
                "cooling": args.cooling, "patience": args.patience, "Tmin": args.Tmin,
                "alpha": a_val, "grid_with_outputs": True, "no_alns": bool(args.no_alns),
            }
            summary_path = os.path.join(MAPS_DIR, f"run_summary_{scen}_{tag}.json")
            save_summary_json(summary_path, meta, [sumrow])

        # 4) Línea comparativa en consola
        dist_total = sum(route_distance(r) for r,_,_ in routes)
        oper_total = sum(route_operational_cost(r, cap) for r,_,cap in routes)
        comp_total = sum(route_compact_cost(r) for r,_,_ in routes)
        Z_val = model_objective(routes, alpha=a_val)
        print(">> {:<22} | {:>3} | {:>8,.0f} | {:>10,.0f} | {:>8,.0f} | {:>10,.0f}".format(
            scen, len(routes), dist_total, oper_total, comp_total, Z_val))

    # ---- alpha_sweep con soporte de outputs por α ----
    def alpha_sweep(alpha_list: list, args, tag: str, maps_dir: str, verbose=False, do_outputs=False):
        rows=[]
        best_alpha=None
        best_Z=float("inf")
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
                print(f"[SWEEP] α={a_val:<6g} | Veh={res['vehicles']:>3} | Dist={res['distance_m']:>10,.0f} | "
                      f"Cost={res['oper_cost']:>10,.0f} | Comp={res['compact_cost']:>10,.0f} | Z={Z:>12,.0f}")

            # === exportar también rutas/mapas/summary para cada α ===
            if do_outputs:
                label = "ALNS" if not args.no_alns else "Solomon"
                emit_outputs_for_alpha(a_val, routes, label)

        df = pd.DataFrame(rows).sort_values("alpha").reset_index(drop=True)
        out_csv = os.path.join(maps_dir, f"alpha_sweep_{tag}.csv")
        df.to_csv(out_csv, index=False)

        if args.plot_alpha:
            try:
                import matplotlib.pyplot as plt

                df = df.sort_values("alpha").reset_index(drop=True)
                alphas = df["alpha"].values
                oper   = df["oper_cost"].values.astype(float)
                comp   = df["compact_cost"].values.astype(float)

                if (df["alpha"] == 0).any():
                    base_idx = int(df.index[df["alpha"] == 0][0])
                else:
                    base_idx = 0

                oper0 = max(1e-9, oper[base_idx])
                comp0 = max(1e-9, comp[base_idx])

                oper_idx = 100.0 * oper / oper0
                comp_idx = 100.0 * comp / comp0

                fig = plt.figure(figsize=(7.2, 4.2), dpi=140)
                ax = plt.gca()
                ax.plot(alphas, oper_idx, marker="o", label="Costo operativo (índice)")
                ax.plot(alphas, comp_idx, marker="^", label="Compacidad (índice)")
                ax.set_xlabel("α (peso compacidad)")
                ax.set_ylabel("Índice (100 = valor base)")
                ax.set_title("Barrido de α: costo operativo vs compacidad (índice)")
                pad = 5
                low = min(oper_idx.min(), comp_idx.min())
                high = max(oper_idx.max(), comp_idx.max())
                ax.set_ylim(max(0, low - pad), high + pad)
                ax.grid(True, linestyle="--", alpha=0.35)
                ax.legend(loc="best")
                png_path = os.path.join(maps_dir, f"alpha_index_cost_compact_{tag}.png")
                fig.tight_layout()
                fig.savefig(png_path)
                print(f"[PLOT] {os.path.abspath(png_path)}")
            except Exception as e:
                print(f"[PLOT][WARN] No se pudo generar PNG: {e}")

        print(f"[SWEEP] CSV: {os.path.abspath(out_csv)} | Mejor α ≈ {best_alpha} (Z={best_Z:,.0f})")
        return out_csv, best_alpha, best_Z

    # === REPLAY desde CSV de rutas ===========================
    def _summary_of_routes(name, routes, alpha):
        return {
            "name": name,
            "alpha": float(alpha),
            "vehicles": int(len(routes)),
            "distance_m": float(sum(route_distance(r) for r,_,_ in routes)),
            "oper_cost": float(sum(route_operational_cost(r, cap) for r,_,cap in routes)),
            "compact_cost": float(sum(route_compact_cost(r) for r,_,_ in routes)),
            "total_time_s": int(solution_total_time_seconds(routes)),
            "makespan_s": int(solution_makespan_seconds(routes)),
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
        print("Escenario                 | Veh | Dist (m) | Operativo | Compac  | Tiempo   | Makespan  | Z(Modelo)")
        for r in rows:
            print("{:<22} | {:>3} | {:>8,.0f} | {:>10,.0f} | {:>8,.0f} | {:>8} | {:>9} | {:>10,.0f}".format(
                f"{r['name']} α={r['alpha']}", r["vehicles"], r["distance_m"],
                r["oper_cost"], r["compact_cost"], _fmt_hhmm(int(r.get("total_time_s",0))),
                _fmt_hhmm(int(r.get("makespan_s",0))), r["Z_model"]))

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
        print("Escenario                 | Veh | Dist (m) | Operativo | Compac  | Tiempo   | Makespan  | Z(Modelo)")
        for sc, routes in scenarios.items():
            a_val = alpha_from_name(sc)
            fixed=[]
            for (r, _T, cap) in routes:
                feas, T = compute_schedule(r)
                if not feas:
                    T = None
                fixed.append((r, T, cap))
            Z = model_objective(fixed, alpha=a_val)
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

    # If replay CSV, do and exit
    if args.replay_csv:
        replay_from_routes_csv(args.replay_csv, theme=args.theme, palette=args.palette,
                               make_maps=not args.no_maps, maps_dir=MAPS_DIR)
        return

    # MODO α ÚNICO
    if args.alpha_one is not None:
        a1 = float(args.alpha_one)

        routes_sol, _ = solomon_I1(alpha_comp_for_seed=a1)
        Z_sol = model_objective(routes_sol, alpha=a1)

        if not args.no_alns:
            routes_alns, Z_alns, _stats = alns(
                routes_base=routes_sol,
                iters=args.iters, q_frac=(args.qmin, args.qmax),
                temp0=args.temp0, cooling=args.cooling, patience=args.patience, T_min=args.Tmin,
                seed=args.seed, alpha=a1, alpha_insertion=a1
            )
        else:
            routes_alns, Z_alns = [], float("nan")

        def _tot_dist(R): return sum(route_distance(r) for r,_,_ in R)
        def _tot_comp(R): return sum(route_compact_cost(r) for r,_,_ in R)
        def _tot_oper(R): return sum(route_operational_cost(r,cap) for r,_,cap in R)
        def _tot_time(R): return solution_total_time_seconds(R)
        def _mkspan(R):   return solution_makespan_seconds(R)

        print("\n===== COMPARATIVO (α único) =====")
        print("Escenario           | Veh | Dist (m) | Operativo | Compac  | Tiempo   | Makespan  | Z(Modelo)")
        print("Solomon α={:<4}     | {:>3} | {:>8,.0f} | {:>10,.0f} | {:>8,.0f} | {:>8} | {:>9} | {:>10,.0f}".format(
            a1, len(routes_sol), _tot_dist(routes_sol), _tot_oper(routes_sol), _tot_comp(routes_sol),
            _fmt_hhmm(_tot_time(routes_sol)), _fmt_hhmm(_mkspan(routes_sol)), Z_sol))
        if not args.no_alns:
            print("ALNS    α={:<4}     | {:>3} | {:>8,.0f} | {:>10,.0f} | {:>8,.0f} | {:>8} | {:>9} | {:>10,.0f}".format(
                a1, len(routes_alns), _tot_dist(routes_alns), _tot_oper(routes_alns), _tot_comp(routes_alns),
                _fmt_hhmm(_tot_time(routes_alns)), _fmt_hhmm(_mkspan(routes_alns)), Z_alns))

        if args.save_summary:
            rows_sum = []
            rows_sum.append(_summary_of_routes("Solomon_one", routes_sol, a1))
            if not args.no_alns:
                rows_sum.append(_summary_of_routes("ALNS_one", routes_alns, a1))
            summary_path = os.path.join(MAPS_DIR, f"run_summary_one_{now_tag()}.json")
            meta = {
                "tag": now_tag(), "data_dir": os.path.abspath(DATA_DIR),
                "seed": args.seed, "iters": args.iters,
                "qmin": args.qmin, "qmax": args.qmax, "temp0": args.temp0,
                "cooling": args.cooling, "patience": args.patience, "Tmin": args.Tmin,
                "alpha_one": a1, "no_alns": bool(args.no_alns),
            }
            save_summary_json(summary_path, meta, rows_sum)

        if args.export_csv:
            rows=[]
            def _rows(name, R):
                for k,(r,T,cap) in enumerate(R, start=1):
                    for idx,node in enumerate(r):
                        rows.append({
                            "scenario": name, "vehicle": int(k), "step": int(idx), "node": int(node),
                            "lat": float(coords[node][0]), "lon": float(coords[node][1]),
                            "arrival_time": None if (T is None or idx>=len(T)) else int(T[idx]),
                            "service": 0 if node in (DEP_OUT,DEP_IN) else int(service[node]),
                            "capacity": float(cap),
                        })
            _rows(f"Solomon_a{a1}", routes_sol)
            if not args.no_alns: _rows(f"ALNS_a{a1}", routes_alns)
            out_csv = os.path.join(DATA_DIR, f"routes_all_one_{now_tag()}.csv")
            pd.DataFrame(rows).to_csv(out_csv, index=False)

        if not args.no_maps:
            t = now_tag(); dep_xy = (depot_lat, depot_lon)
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
        return

    # barrido de α
    alpha_list = parse_alpha_grid(args.alpha_grid)
    if alpha_list:
        print("\n===== BARRIDO DE α =====")
        _csv, best_alpha, best_Z = alpha_sweep(
            alpha_list, args, tag, MAPS_DIR,
            verbose=True,
            do_outputs=args.grid_with_outputs
        )
        return

    # Pipeline clásico: 4 escenarios con dos alfas
    def tot_dist(routes): return sum(route_distance(r) for r,_,_ in routes)
    def tot_comp(routes): return sum(route_compact_cost(r) for r,_,_ in routes)
    def tot_oper(routes): return sum(route_operational_cost(r,cap) for r,_,cap in routes)
    def tot_time(routes): return solution_total_time_seconds(routes)
    def mkspan(routes):   return solution_makespan_seconds(routes)

    alpha_base   = float(args.alpha_base)
    alpha_visual = float(args.alpha_visual)
    alpha_seed   = alpha_visual if args.alpha_seed is None else float(args.alpha_seed)

    # 1) Solomon α_base
    routes_sol_base, _ = solomon_I1(alpha_comp_for_seed=0.0)
    Z_sol_base = model_objective(routes_sol_base, alpha=alpha_base)
    chk_sol_base = check_constraints(routes_sol_base, alpha=alpha_base)

    # 2) ALNS α_base desde (1)
    if not args.no_alns:
        routes_alns_base, Z_alns_base, _ = alns(
            routes_base=routes_sol_base,
            iters=args.iters, q_frac=(args.qmin, args.qmax),
            temp0=args.temp0, cooling=args.cooling, patience=args.patience, T_min=args.Tmin,
            seed=args.seed, alpha=alpha_base, alpha_insertion=alpha_base
        )
        chk_alns_base = check_constraints(routes_alns_base, alpha=alpha_base)
    else:
        routes_alns_base, Z_alns_base, chk_alns_base = [], float('nan'), {'violations':{}, 'Z': float('nan')}

    # 3) Solomon α_visual (semilla usando alpha_seed)
    routes_sol_vis, _ = solomon_I1(alpha_comp_for_seed=alpha_seed)
    Z_sol_vis = model_objective(routes_sol_vis, alpha=alpha_visual)
    chk_sol_vis = check_constraints(routes_sol_vis, alpha=alpha_visual)

    # 4) ALNS α_visual desde (3)
    if not args.no_alns:
        routes_alns_vis, Z_alns_vis, _ = alns(
            routes_base=routes_sol_vis,
            iters=args.iters, q_frac=(args.qmin, args.qmax),
            temp0=args.temp0, cooling=args.cooling, patience=args.patience, T_min=args.Tmin,
            seed=args.seed, alpha=alpha_visual, alpha_insertion=alpha_visual
        )
        chk_alns_vis = check_constraints(routes_alns_vis, alpha=alpha_visual)
    else:
        routes_alns_vis, Z_alns_vis, chk_alns_vis = [], float('nan'), {'violations':{}, 'Z': float('nan')}

    # --------- Tabla comparativa (con tiempos) ----------
    print("\n===== COMPARATIVO (con verificador{} ) =====".format(" DESACT." if args.no_verify else ""))
    print("Escenario                 | Veh | Dist (m) | Operativo | Compac  | Tiempo   | Makespan  | Z(Modelo)")
    print("Solomon α={:<4}           | {:>3} | {:>8,.0f} | {:>10,.0f} | {:>8,.0f} | {:>8} | {:>9} | {:>10,.0f}".format(
        alpha_base, len(routes_sol_base), tot_dist(routes_sol_base), tot_oper(routes_sol_base), tot_comp(routes_sol_base),
        _fmt_hhmm(tot_time(routes_sol_base)), _fmt_hhmm(mkspan(routes_sol_base)), Z_sol_base))
    if not args.no_alns:
        print("ALNS    α={:<4}           | {:>3} | {:>8,.0f} | {:>10,.0f} | {:>8,.0f} | {:>8} | {:>9} | {:>10,.0f}".format(
            alpha_base, len(routes_alns_base), tot_dist(routes_alns_base), tot_oper(routes_alns_base), tot_comp(routes_alns_base),
            _fmt_hhmm(tot_time(routes_alns_base)), _fmt_hhmm(mkspan(routes_alns_base)), Z_alns_base))
    print("Solomon α={:<4}           | {:>3} | {:>8,.0f} | {:>10,.0f} | {:>8,.0f} | {:>8} | {:>9} | {:>10,.0f}".format(
        alpha_visual, len(routes_sol_vis), tot_dist(routes_sol_vis), tot_oper(routes_sol_vis), tot_comp(routes_sol_vis),
        _fmt_hhmm(tot_time(routes_sol_vis)), _fmt_hhmm(mkspan(routes_sol_vis)), Z_sol_vis))
    if not args.no_alns:
        print("ALNS    α={:<4}           | {:>3} | {:>8,.0f} | {:>10,.0f} | {:>8,.0f} | {:>8} | {:>9} | {:>10,.0f}".format(
            alpha_visual, len(routes_alns_vis), tot_dist(routes_alns_vis), tot_oper(routes_alns_vis), tot_comp(routes_alns_vis),
            _fmt_hhmm(tot_time(routes_alns_vis)), _fmt_hhmm(mkspan(routes_alns_vis)), Z_alns_vis))

    # Resumen verificador
    if args.verbose and not args.no_verify:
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

    # ----------------- Guardar resumen  -----------------
    if args.save_summary:
        rows_sum = []
        rows_sum.append(_summary_of_routes("Solomon_base", routes_sol_base, alpha_base))
        if not args.no_alns:
            rows_sum.append(_summary_of_routes("ALNS_base", routes_alns_base, alpha_base))
        rows_sum.append(_summary_of_routes("Solomon_visual", routes_sol_vis, alpha_visual))
        if not args.no_alns:
            rows_sum.append(_summary_of_routes("ALNS_visual", routes_alns_vis, alpha_visual))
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

if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as e:
        print("[ERROR] No se encontró un archivo CSV requerido:", e)
        sys.exit(1)
    except Exception as e:
        print("[ERROR] Ocurrió un problema durante la ejecución:", repr(e))
        sys.exit(1)
