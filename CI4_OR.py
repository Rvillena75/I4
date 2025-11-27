import os
import sys
import math
import pandas as pd
import numpy as np
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

# ================= CONFIGURACIÓN =================
TIME_LIMIT_SEC = 1800    # 1 minuto (aumentar si se quiere mejor calidad)
SCALE_FACTOR = 100     # Para manejar decimales (centavos/cm) como enteros
DATA_DIR = "./"
# =================================================

def hhmm_to_sec(x):
    """Convierte HH:MM:SS a segundos desde la medianoche."""
    if pd.isna(x) or str(x).strip() == "": return 0
    try:
        parts = str(x).strip().split(':')
        if len(parts) == 3: h, m, s = map(float, parts); return int(h * 3600 + m * 60 + s)
        elif len(parts) == 2: h, m = map(int, parts); return h * 3600 + m * 60
    except: pass
    return 0

def create_data_model():
    print("--- Cargando Datos para OR-Tools (Alta Precisión) ---")
    
    # 1. Cargar CSVs
    try:
        dem = pd.read_csv(os.path.join(DATA_DIR, 'demands.csv'))
        veh = pd.read_csv(os.path.join(DATA_DIR, 'vehicles.csv'))
        cost = pd.read_csv(os.path.join(DATA_DIR, 'costs.csv'))
        ov  = pd.read_csv(os.path.join(DATA_DIR, 'overview.csv'))
        # Usamos las matrices pre-calculadas para garantizar consistencia con ALNS/Gurobi
        df_dist = pd.read_csv(os.path.join(DATA_DIR, 'distances.csv'))
        df_time = pd.read_csv(os.path.join(DATA_DIR, 'times.csv'))
    except FileNotFoundError as e:
        print(f"[ERROR] Faltan archivos: {e}"); sys.exit(1)

    # 2. Parámetros de Costo (Crucial para alinear con ALNS)
    beta = float(cost['cost_per_meter'].iloc[0]) if 'cost_per_meter' in cost else 1.0
    base_fix = float(cost['fixed_route_cost'].iloc[0]) if 'fixed_route_cost' in cost else 0.0
    gammaC = float(cost['cost_per_vehicle_capacity'].iloc[0]) if 'cost_per_vehicle_capacity' in cost else 0.0
    print(beta, base_fix, gammaC)
    start_at = hhmm_to_sec(ov['start_at'].iloc[0])
    end_at   = hhmm_to_sec(ov['end_at'].iloc[0])

    # 3. Nodos (Depósito + Clientes)
    # OR-Tools requiere índice 0 para depósito
    depot_lat = float(ov.get('depot_latitude', ov.get('depot_lat')).iloc[0])
    depot_lon = float(ov.get('depot_longitude', ov.get('depot_lon')).iloc[0])
    
    # Lista de nodos: [Depósito, Cliente 1, Cliente 2, ...]
    # Guardamos metadatos para reconstruir solución
    node_data = [{
        'id': 0, 'lat': depot_lat, 'lon': depot_lon, 
        'demand': 0, 'service': 0, 
        'tw_start': start_at, 'tw_end': end_at
    }]
    
    for idx, row in dem.iterrows():
        ts = hhmm_to_sec(row.get('tw_start'))
        te = hhmm_to_sec(row.get('tw_end'))
        node_data.append({
            'id': idx + 1,
            'lat': row['latitude'], 'lon': row['longitude'],
            'demand': int(row['size']),
            'service': int(row['stop_time']) if pd.notna(row.get('stop_time')) else 0,
            'tw_start': ts if ts > 0 else start_at,
            'tw_end': te if te > 0 else end_at
        })
    
    num_nodes = len(node_data)
    
    # 4. Matrices (D y T)
    # Usamos factor de escala para evitar errores de punto flotante en OR-Tools
    # D[i][j] en "centímetros" si scale=100
    D = np.zeros((num_nodes, num_nodes), dtype=int)
    T = np.zeros((num_nodes, num_nodes), dtype=int)
    
    # Mapeo de coordenadas a índice de nodo
    def mk_key(lat, lon): return (round(float(lat), 5), round(float(lon), 5))
    coord_map = {}
    for i, n in enumerate(node_data):
        k = mk_key(n['lat'], n['lon'])
        if k not in coord_map: coord_map[k] = []
        coord_map[k].append(i)

    # Llenado usando los CSVs
    print("[OR-TOOLS] Construyendo matrices exactas...")
    for row in df_dist.itertuples():
        k_orig = mk_key(row.origin_latitude, row.origin_longitude)
        k_dest = mk_key(row.destination_latitude, row.destination_longitude)
        if k_orig in coord_map and k_dest in coord_map:
            val_scaled = int(row.distance * SCALE_FACTOR) # Metros * 100
            for u in coord_map[k_orig]:
                for v in coord_map[k_dest]:
                    D[u,v] = val_scaled

    for row in df_time.itertuples():
        k_orig = mk_key(row.origin_latitude, row.origin_longitude)
        k_dest = mk_key(row.destination_latitude, row.destination_longitude)
        if k_orig in coord_map and k_dest in coord_map:
            val = int(row.time) 
            for u in coord_map[k_orig]:
                for v in coord_map[k_dest]:
                    T[u,v] = val

    # 5. Flota (Vehículos)
    # Cargamos CADA vehículo individualmente para respetar la heterogeneidad
    # Ordenamos por capacidad para ayudar al solver (heurística interna)
    veh_sorted = veh.sort_values('capacity').reset_index(drop=True)
    vehicle_capacities = veh_sorted['capacity'].astype(int).tolist()
    vehicle_ids = veh_sorted['id'].tolist()
    num_vehicles = len(vehicle_capacities)
    
    # Calculamos costos fijos PRE-ESCALADOS
    # Costo Fijo = Base + (Capacidad * Gamma)
    vehicle_costs = []
    for cap in vehicle_capacities:
        f_cost = base_fix + (cap * gammaC)
        vehicle_costs.append(int(f_cost * SCALE_FACTOR))

    data = {
        'dist_matrix': D,
        'time_matrix': T,
        'time_windows': [(n['tw_start'], n['tw_end']) for n in node_data],
        'demands': [n['demand'] for n in node_data],
        'service_times': [n['service'] for n in node_data],
        'num_vehicles': num_vehicles,
        'vehicle_capacities': vehicle_capacities,
        'vehicle_fixed_costs': vehicle_costs,
        'vehicle_ids': vehicle_ids,
        'depot': 0,
        'beta': beta,
        'scale': SCALE_FACTOR,
        'horizon': end_at + 3600 # Horizonte temporal holgado
    }
    return data

def main():
    data = create_data_model()
    manager = pywrapcp.RoutingIndexManager(len(data['dist_matrix']), data['num_vehicles'], data['depot'])
    routing = pywrapcp.RoutingModel(manager)

    # --- 1. Definición de Costos de Arco (Variable) ---
    # Costo = Distancia * Beta
    # OR-Tools minimiza esto + Costos Fijos
    def arc_cost_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        dist_scaled = data['dist_matrix'][from_node][to_node]
        # Costo variable escalado = (Distancia * 100) * Beta
        # Como Beta suele ser 1.0 o 1.5 (float), convertimos a int
        return int(dist_scaled * data['beta'])

    transit_callback_index = routing.RegisterTransitCallback(arc_cost_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    # --- 2. Costos Fijos por Vehículo ---
    # Esto es CLAVE para que coincida con ALNS: Si uso un camión grande, pago más.
    # Esto fuerza al solver a usar los camiones más pequeños posibles.
    for i in range(data['num_vehicles']):
        routing.SetFixedCostOfVehicle(data['vehicle_fixed_costs'][i], i)

    # --- 3. Restricción de Capacidad ---
    def demand_callback(from_index):
        return data['demands'][manager.IndexToNode(from_index)]

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,  # null capacity slack
        data['vehicle_capacities'],
        True,  # start cumul to zero
        'Capacity')

    # --- 4. Restricción de Tiempo (Ventanas) ---
    def time_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        # Tiempo viaje + Tiempo servicio
        return data['time_matrix'][from_node][to_node] + data['service_times'][from_node]

    time_callback_index = routing.RegisterTransitCallback(time_callback)
    routing.AddDimension(
        time_callback_index,
        3600 * 4,  # max waiting time (4 horas holgura)
        data['horizon'],  # max time per vehicle
        False,  # Don't force start to zero
        'Time')
    
    time_dimension = routing.GetDimensionOrDie('Time')
    for location_idx, (start, end) in enumerate(data['time_windows']):
        index = manager.NodeToIndex(location_idx)
        time_dimension.CumulVar(index).SetRange(start, end)

    # --- 5. Configuración del Solver ---
    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    # Usamos GUIDED_LOCAL_SEARCH para escapar mínimos locales (similar a ALNS)
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC)
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH)
    search_parameters.time_limit.seconds = TIME_LIMIT_SEC
    # search_parameters.log_search = True # Descomentar para ver log detallado

    print(f"[OR-TOOLS] Optimizando por {TIME_LIMIT_SEC}s usando Guided Local Search...")
    solution = routing.SolveWithParameters(search_parameters)

    # --- 6. Reporte de Resultados (Formato ALNS) ---
    if solution:
        print_solution(data, manager, routing, solution)
    else:
        print("No se encontró solución.")

def print_solution(data, manager, routing, solution):
    print("\n" + "="*80)
    print(" RESULTADOS OR-TOOLS (Alineados)")
    print("="*80)
    
    total_dist_m = 0
    total_fixed_cost = 0
    total_var_cost = 0
    vehicles_used = 0
    
    # Encabezado tabla detalle
    print(f"{'Vehículo':<10} | {'Capacidad':<10} | {'Carga':<8} | {'Dist(km)':<10} | {'Costo Op.'}")
    print("-" * 65)

    for vehicle_id in range(data['num_vehicles']):
        index = routing.Start(vehicle_id)
        if routing.IsEnd(solution.Value(routing.NextVar(index))):
            continue

        vehicles_used += 1
        route_dist_scaled = 0
        route_load = 0
        
        while not routing.IsEnd(index):
            node_index = manager.IndexToNode(index)
            route_load += data['demands'][node_index]
            previous_index = index
            index = solution.Value(routing.NextVar(index))
            route_dist_scaled += data['dist_matrix'][manager.IndexToNode(previous_index)][manager.IndexToNode(index)]

        # Cálculos de costo reales (Deshaciendo el escalado)
        # Costo Fijo real
        fixed_real = data['vehicle_fixed_costs'][vehicle_id] / data['scale']
        # Distancia real (m)
        dist_real_m = route_dist_scaled / data['scale']
        # Costo Variable real
        var_real = dist_real_m * data['beta']
        
        route_total_cost = fixed_real + var_real
        
        total_dist_m += dist_real_m
        total_fixed_cost += fixed_real
        total_var_cost += var_real
        
        print(f"{data['vehicle_ids'][vehicle_id]:<10} | {data['vehicle_capacities'][vehicle_id]:<10} | {route_load:<8} | {dist_real_m/1000:<10.2f} | ${route_total_cost:,.0f}")

    total_cost = total_fixed_cost + total_var_cost

    print("-" * 80)
    print(f"RESUMEN FINAL COMPARATIVO (vs ALNS):")
    print("-" * 80)
    print(f"{'Vehículos':<10} : {vehicles_used}")
    print(f"{'Distancia':<10} : {total_dist_m/1000:.2f} km")
    print(f"{'Costo Fijo':<10} : ${total_fixed_cost:,.2f}")
    print(f"{'Costo Var.':<10} : ${total_var_cost:,.2f}")
    print("-" * 30)
    print(f"{'COSTO TOTAL':<10} : ${total_cost:,.2f}")
    print("=" * 80)

if __name__ == '__main__':
    main()