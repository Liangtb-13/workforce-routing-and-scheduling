import copy
import math
import pickle
import time
from pathlib import Path

import gurobipy
import numpy as np
import pandas as pd
from gurobipy import GRB

DATA_DIR = Path.cwd()  # Directory containing the four Excel inputs.
TRAVEL_WORKBOOK = "Travel time and cost.xlsx"  # Workbook containing both travel matrices.
TRAVEL_TIME_SHEET = "Sheet2"  # Travel time matrix sheet.
TRAVEL_COST_SHEET = "Sheet3"  # Travel cost matrix sheet.
LOCATION_COLUMN = 10  # Zero-based location column in the task attribute sheet.
DEPOT_LOCATION = 1  # Depot location identifier in the travel matrices.
OUTPUT_FILE = "ALR+SSG_test-1.pkl"  # Pickle stream of initialization and accepted iterates.

WORKERS_PER_CREW = 10  # Number of technicians in each crew.
WORKLOAD_RANGES = (30, 30, 30)  # Maximum workload range for each crew.
CREW_ORDER = (1, 2, 0)  # Zero-based crew order for each sequential sweep.
BIG_M = 6000  # Big-M constant for temporal constraints.
TIME_HORIZON = 720  # Upper bound on task start times.
INITIAL_FIXED_TASKS = 4  # Number of trailing tasks preassigned in the first sweep buffer.

PENALTY_FACTOR = 0.5  # Fixed augmented Lagrangian penalty factor.
ESTIMATED_DUAL_VALUE = 553  # Instance-specific estimate of Phi_alpha* in Eq. (26).
INITIAL_STEP_FACTOR = 0.714  # Initial scaling omega^0 in Eq. (26), between zero and one.
ETA = 2.0  # Eta in Eq. (28), greater than one.
STEP_EXPONENT = 0.5  # Exponent r in Eq. (28), between zero and one.
MULTIPLIER_TOLERANCE = 0.05  # Tolerance for the sum of multiplier increment norms in Eq. (34).
MAX_DUAL_UPDATES = 19  # Maximum multiplier updates after initialization.

INITIAL_TIME_LIMIT = 10.0  # Time limit for the initial relaxed model, in seconds.
SUBPROBLEM_TIME_LIMIT = 100.0  # Time limit per worker in the first sweep, in seconds.
EXTENDED_TIME_LIMIT = 200.0  # Time limit per worker in the retry sweep, in seconds.
MIP_GAP = 0.01  # Relative Gurobi MIP gap target.

worker = WORKERS_PER_CREW
crew = len(WORKLOAD_RANGES)
M = BIG_M
R_max = WORKLOAD_RANGES


def solve_initial_relaxation():
    MODEL = gurobipy.Model()
    MODEL.setParam('OutputFlag', 1)

    A = MODEL.addVars(crew, worker, task + 1, task + 1, vtype=GRB.BINARY, name="A")
    Z_me = MODEL.addVars(undirected_edge_size, vtype=GRB.BINARY, name="Z_me")
    T_on = MODEL.addVars(task, lb=0, ub=TIME_HORIZON, vtype=GRB.CONTINUOUS, name="T_on")
    r = MODEL.addVars(crew, worker, task, vtype=GRB.BINARY, name="r")
    Auxiliary_lamda = MODEL.addVars(crew, worker, worker, lb=0, vtype=GRB.CONTINUOUS, name="Auxiliary_lamda")
    Auxiliary_nu = MODEL.addVars(crew, task, 2, lb=0, vtype=GRB.CONTINUOUS, name="Auxiliary_nu")

    formula = sum(travel_cost[i1][j1] * A[c, g, i1, j1] for c in range(crew) for g in range(worker) for i1 in range(task + 1) for j1 in range(task + 1))

    formula1 = 0
    for c in range(crew):
        for g in range(worker):
            for g1 in range(worker):
                formula11 = sum(r[c, g, i1] * T_work[i1 + 1] for i1 in range(task))
                formula12 = sum(r[c, g1, i1] * T_work[i1 + 1] for i1 in range(task))
                formula1 += lamda[c][g][g1] * (formula11 - formula12 - R_max[c])

    formula2 = sum(nu[c][i1] * (Wci[c][i1] - sum(r[c, g, i1] for g in range(worker))) for c in range(crew) for i1 in range(task))

    formula_forall = formula + formula1 + formula2

    for c in range(crew):
        for g in range(worker):
            for g1 in range(worker):
                formula1 = sum(r[c, g, i1] * T_work[i1 + 1] for i1 in range(task))
                formula2 = sum(r[c, g1, i1] * T_work[i1 + 1] for i1 in range(task))
                formula_forall += PENALTY_FACTOR * (formula1 - formula2 - R_max[c] + Auxiliary_lamda[c, g, g1])

    for c in range(crew):
        for i1 in range(task):
            formula1 = sum(r[c, g, i1] for g in range(worker))
            formula_forall += PENALTY_FACTOR * (formula1 - Wci[c][i1] + Auxiliary_nu[c, i1, 0])
            formula_forall += PENALTY_FACTOR * (Wci[c][i1] - formula1 + Auxiliary_nu[c, i1, 1])

    MODEL.setObjective(formula_forall, sense=gurobipy.GRB.MINIMIZE)

    for c in range(crew):
        for g in range(worker):
            for g1 in range(worker):
                formula1 = sum(r[c, g, i1] * T_work[i1 + 1] for i1 in range(task))
                formula2 = sum(r[c, g1, i1] * T_work[i1 + 1] for i1 in range(task))
                MODEL.addConstr(formula1 - formula2 - R_max[c] + Auxiliary_lamda[c, g, g1] >= 0)

    for c in range(crew):
        for i1 in range(task):
            formula1 = sum(r[c, g, i1] for g in range(worker))
            MODEL.addConstr(formula1 - Wci[c][i1] + Auxiliary_nu[c, i1, 0] >= 0)
            MODEL.addConstr(Wci[c][i1] - formula1 + Auxiliary_nu[c, i1, 1] >= 0)

    for c in range(crew):
        for g in range(worker):
            for i1 in range(task):
                if Wci[c][i1] == 0:
                    MODEL.addConstr(r[c, g, i1] == 0)
                if Wci[c][i1] == worker:
                    MODEL.addConstr(r[c, g, i1] == 1)

    for i in range(undirected_edge_size):
        MODEL.addConstr(T_on[undirected_edge[0][i] - 1] - T_on[undirected_edge[1][i] - 1] - T_work[undirected_edge[1][i]] >= -M * Z_me[i])
        MODEL.addConstr(T_on[undirected_edge[1][i] - 1] - T_on[undirected_edge[0][i] - 1] - T_work[undirected_edge[0][i]] >= -M * (1 - Z_me[i]))

    for i in range(task):
        MODEL.addConstr(T_lowerbound[i + 1] <= T_on[i])
        MODEL.addConstr(T_upperbound[i + 1] - T_work[i + 1] >= T_on[i])

    for i in range(directed_edge_size):
        MODEL.addConstr(T_on[directed_edge[0][i] - 1] + T_work[directed_edge[0][i]] <= T_on[directed_edge[1][i] - 1])

    for c in range(crew):
        for g in range(worker):
            for i in range(task + 1):
                formula = sum(A[c, g, i, j] for j in range(task + 1))
                formula1 = sum(A[c, g, j, i] for j in range(task + 1))
                if i <= task - 1:
                    MODEL.addConstr(A[c, g, i, i] == 0)
                    MODEL.addConstr(formula == r[c, g, i])
                    MODEL.addConstr(formula1 == r[c, g, i])
                if i == task:
                    MODEL.addConstr(formula == 1)
                    MODEL.addConstr(formula1 == 1)

    for c in range(crew):
        for g in range(worker):
            for i in range(task):
                for j in range(task):
                    MODEL.addConstr(T_on[j] - T_on[i] - T_work[i + 1] - M * (r[c, g, i] + r[c, g, j] - 2) + M * (1 - A[c, g, i, j]) >= travel_time[i][j])

    MODEL.setParam('MIPGap', MIP_GAP)
    MODEL.setParam('TimeLimit', INITIAL_TIME_LIMIT)
    MODEL.optimize()
    if MODEL.SolCount == 0:
        raise RuntimeError(f"Initialization found no incumbent (Gurobi status {MODEL.Status}).")

    r_result = [[[MODEL.getVarByName(f"r[{c},{g},{i}]").X for i in range(task)] for g in range(worker)] for c in range(crew)]
    A_result = [[[[MODEL.getVarByName(f"A[{c},{g},{i},{j}]").X for j in range(task + 1)] for i in range(task + 1)] for g in range(worker)] for c in range(crew)]

    return {"result_forall_A": A_result, "result_forall_r": r_result}


def solve_worker_subproblem(c_forsub, g_forsub, time_limit):
    SUB_MODEL = gurobipy.Model()
    SUB_MODEL.setParam('OutputFlag', 0)

    A = SUB_MODEL.addVars(task + 1, task + 1, vtype=GRB.BINARY, name="A")
    Z_me = SUB_MODEL.addVars(undirected_edge_size, vtype=GRB.BINARY, name="Z_me")
    T_on = SUB_MODEL.addVars(task, lb=0, ub=TIME_HORIZON, vtype=GRB.CONTINUOUS, name="T_on")
    r = SUB_MODEL.addVars(task, vtype=GRB.BINARY, name="r")
    Auxiliary_sub_lamda = SUB_MODEL.addVars(worker, 2, lb=0, vtype=GRB.CONTINUOUS, name="Auxiliary_sub_lamda")
    Auxiliary_sub_nu = SUB_MODEL.addVars(task, 2, lb=0, vtype=GRB.CONTINUOUS, name="Auxiliary_sub_nu")

    formula = sum(travel_cost[i1][j1] * A[i1, j1] for i1 in range(task + 1) for j1 in range(task + 1))

    formula1 = 0
    for g1 in range(worker):
        formula11 = sum(r[i1] * T_work[i1 + 1] for i1 in range(task))
        formula1 += lamda[c_forsub][g_forsub][g1] * (formula11 - R_max[c_forsub]) - lamda[c_forsub][g1][g_forsub] * formula11

    formula2 = sum(nu[c_forsub][i1] * (Wci[c_forsub][i1] / worker - r[i1]) for i1 in range(task))

    formula3 = 0
    for g1 in range(worker):
        if g1 != g_forsub:
            formula31 = sum(r[i1] * T_work[i1 + 1] for i1 in range(task))
            formula32 = sum(r_buffer[c_forsub][g1][i1] * T_work[i1 + 1] for i1 in range(task))
            formula3 += formula31 - formula32 - R_max[c_forsub] + Auxiliary_sub_lamda[g1, 0]
            formula3 += formula32 - formula31 - R_max[c_forsub] + Auxiliary_sub_lamda[g1, 1]

    formula4 = 0
    for i1 in range(task):
        formula41 = sum(r_buffer[c_forsub][g][i1] for g in range(worker) if g != g_forsub) + r[i1]
        formula4 += formula41 - Wci[c_forsub][i1] + Auxiliary_sub_nu[i1, 0]
        formula4 += Wci[c_forsub][i1] - formula41 + Auxiliary_sub_nu[i1, 1]

    SUB_MODEL.setObjective(formula + formula1 + formula2 + PENALTY_FACTOR * (formula3 + formula4), sense=gurobipy.GRB.MINIMIZE)

    for g1 in range(worker):
        if g1 != g_forsub:
            formula31 = sum(r[i1] * T_work[i1 + 1] for i1 in range(task))
            formula32 = sum(r_buffer[c_forsub][g1][i1] * T_work[i1 + 1] for i1 in range(task))
            SUB_MODEL.addConstr(formula31 - formula32 - R_max[c_forsub] + Auxiliary_sub_lamda[g1, 0] >= 0)
            SUB_MODEL.addConstr(formula32 - formula31 - R_max[c_forsub] + Auxiliary_sub_lamda[g1, 1] >= 0)

    for i1 in range(task):
        formula41 = sum(r_buffer[c_forsub][g][i1] for g in range(worker) if g != g_forsub) + r[i1]
        SUB_MODEL.addConstr(formula41 - Wci[c_forsub][i1] + Auxiliary_sub_nu[i1, 0] >= 0)
        SUB_MODEL.addConstr(Wci[c_forsub][i1] - formula41 + Auxiliary_sub_nu[i1, 1] >= 0)

    for i1 in range(task):
        if Wci[c_forsub][i1] == 0:
            SUB_MODEL.addConstr(r[i1] == 0)
        if Wci[c_forsub][i1] == worker:
            SUB_MODEL.addConstr(r[i1] == 1)

    for i1 in range(undirected_edge_size):
        SUB_MODEL.addConstr(T_on[undirected_edge[0][i1] - 1] - T_on[undirected_edge[1][i1] - 1] - T_work[undirected_edge[1][i1]] >= -M * Z_me[i1])
        SUB_MODEL.addConstr(T_on[undirected_edge[1][i1] - 1] - T_on[undirected_edge[0][i1] - 1] - T_work[undirected_edge[0][i1]] >= -M * (1 - Z_me[i1]))

    for i1 in range(task):
        SUB_MODEL.addConstr(T_lowerbound[i1 + 1] <= T_on[i1])
        SUB_MODEL.addConstr(T_upperbound[i1 + 1] - T_work[i1 + 1] >= T_on[i1])

    for i1 in range(directed_edge_size):
        SUB_MODEL.addConstr(T_on[directed_edge[0][i1] - 1] + T_work[directed_edge[0][i1]] <= T_on[directed_edge[1][i1] - 1])

    for i1 in range(task + 1):
        formula = sum(A[i1, j1] for j1 in range(task + 1))
        formula1 = sum(A[j1, i1] for j1 in range(task + 1))
        if i1 <= task - 1:
            SUB_MODEL.addConstr(A[i1, i1] == 0)
            SUB_MODEL.addConstr(formula == r[i1])
            SUB_MODEL.addConstr(formula1 == r[i1])
        if i1 == task:
            SUB_MODEL.addConstr(formula == 1)
            SUB_MODEL.addConstr(formula1 == 1)

    for i1 in range(task):
        for j1 in range(task):
            SUB_MODEL.addConstr(T_on[j1] - T_on[i1] - T_work[i1 + 1] - M * (r[i1] + r[j1] - 2) + M * (1 - A[i1, j1]) >= travel_time[i1][j1])

    for c1 in range(crew):
        for g1 in range(worker):
            for i1 in range(task):
                for j1 in range(task):
                    if A_buffer[c1][g1][i1][j1] == 1:
                        SUB_MODEL.addConstr(T_on[j1] - T_on[i1] - T_work[i1 + 1] >= travel_time[i1][j1])

    SUB_MODEL.setParam('TimeLimit', time_limit)
    SUB_MODEL.setParam('MIPGap', MIP_GAP)
    SUB_MODEL.optimize()
    if SUB_MODEL.SolCount == 0:
        return None

    r_subresult = [round(r[i].X) for i in range(task)]
    A_subresult = [[round(A[i, j].X) for j in range(task + 1)] for i in range(task + 1)]

    return {"result_for_A": A_subresult, "result_for_r": r_subresult}


def lagrange_dual_function(lamda_input, nu_input, A_input, r_input):
    temp1 = sum(travel_cost[i1][j1] * A_input[c1][g1][i1][j1] for c1 in range(crew) for g1 in range(worker) for i1 in range(task + 1) for j1 in range(task + 1))

    temp2 = 0
    for c1 in range(crew):
        for g1 in range(worker):
            for g11 in range(worker):
                temp21 = sum(r_input[c1][g1][i1] * T_work[i1 + 1] for i1 in range(task))
                temp2 += lamda_input[c1][g1][g11] * (temp21 - R_max[c1]) - lamda_input[c1][g11][g1] * temp21

    temp3 = sum(nu_input[c1][i1] * ((Wci[c1][i1] / worker) - r_input[c1][g1][i1]) for c1 in range(crew) for g1 in range(worker) for i1 in range(task))

    temp4 = 0
    for c in range(crew):
        for g in range(worker):
            for g1 in range(worker):
                formula1 = sum(r_input[c][g][i1] * T_work[i1 + 1] for i1 in range(task))
                formula2 = sum(r_input[c][g1][i1] * T_work[i1 + 1] for i1 in range(task))
                if formula1 - formula2 - R_max[c] >= 0:
                    temp4 += formula1 - formula2 - R_max[c]

    temp5 = 0
    for c in range(crew):
        for i1 in range(task):
            formula1 = sum(r_input[c][g][i1] for g in range(worker))
            temp5 += math.fabs(Wci[c][i1] - formula1)

    total_val = temp1 + temp2 + temp3 + PENALTY_FACTOR * (temp4 + temp5)
    if total_val == 0:
        return {'dual_cost': 0, 'Penalty_proportion': 0}
    else:
        return {'dual_cost': total_val,
                'Penalty_proportion': math.fabs(PENALTY_FACTOR * (temp4 + temp5) / total_val)}


def load_data():
    global task, directed_edge, directed_edge_size, undirected_edge, undirected_edge_size
    global T_lowerbound, T_upperbound, T_work, travel_time, travel_cost, Wci

    File = pd.read_excel(DATA_DIR / "task attribute.xlsx", sheet_name='Sheet1', header=None)
    task = len(File) - 1

    directed_edge = pd.read_excel(DATA_DIR / "Set of directed arcs.xlsx", sheet_name='Sheet1', header=None)
    directed_edge_size = directed_edge.shape[0]

    undirected_edge = pd.read_excel(DATA_DIR / "Set of undirected arcs.xlsx", sheet_name='Sheet1', header=None)
    undirected_edge_size = undirected_edge.shape[0]

    d_crew = File[1]
    d = File[2]
    T_lowerbound = File[7]
    T_upperbound = File[8]
    T_work = File[9]

    df_s2 = pd.read_excel(DATA_DIR / TRAVEL_WORKBOOK, sheet_name=TRAVEL_TIME_SHEET)
    df_s3 = pd.read_excel(DATA_DIR / TRAVEL_WORKBOOK, sheet_name=TRAVEL_COST_SHEET)

    T_df = df_s2.set_index(df_s2.columns[0])
    T_df.columns = [int(c) for c in T_df.columns]
    T_df.index = [int(r) for r in T_df.index]

    C_df = df_s3.set_index(df_s3.columns[0])
    C_df.columns = [int(c) for c in C_df.columns]
    C_df.index = [int(r) for r in C_df.index]

    task_locs = [int(File[LOCATION_COLUMN][i + 1]) for i in range(task)]
    all_locs = task_locs + [DEPOT_LOCATION]

    travel_cost = np.zeros((task + 1, task + 1))
    travel_time = np.zeros((task + 1, task + 1))

    for i in range(task + 1):
        for j in range(task + 1):
            from_loc = all_locs[i]
            to_loc = all_locs[j]
            if from_loc != to_loc:
                travel_cost[i][j] = C_df.loc[from_loc, to_loc]
                travel_time[i][j] = T_df.loc[from_loc, to_loc]

    travel_cost = travel_cost.T
    travel_time = travel_time.T

    Wci = [[0 for i in range(task)] for c in range(crew)]
    for i in range(task):
        if d_crew[i + 1] != 0:
            Wci[d_crew[i + 1] - 1][i] = d[i + 1]
        else:
            for c in range(crew):
                Wci[c][i] = worker


def surrogate_subgradient(assignments):
    assignments = np.asarray(assignments)
    work = np.asarray(T_work.iloc[1:], dtype=float)
    workloads = assignments @ work
    grad_lamda = workloads[:, :, None] - workloads[:, None, :] - np.asarray(R_max)[:, None, None]
    grad_nu = np.asarray(Wci) - assignments.sum(axis=1)
    return grad_lamda, grad_nu


def calculate_step_size(iteration, value, norm, previous_step, previous_norm):
    if iteration == 0:
        return INITIAL_STEP_FACTOR * (ESTIMATED_DUAL_VALUE - value) / norm**2

    p = 1 - 1 / iteration**STEP_EXPONENT
    omega = 1 - 1 / (ETA * iteration**p)
    return omega * previous_step * previous_norm / norm


def solve_sweep(seed_assignments, time_limit):
    global A_buffer, r_buffer

    A_buffer = np.zeros((crew, worker, task + 1, task + 1), dtype=np.int8).tolist()
    r_buffer = copy.deepcopy(seed_assignments)
    for c in CREW_ORDER:
        for g in range(worker):
            result = solve_worker_subproblem(c, g, time_limit)
            if result is None:
                print(f"No incumbent for crew {c + 1}, worker {g + 1} (limit {time_limit:g} s).")
                return None

            A_buffer[c][g] = result["result_for_A"]
            r_buffer[c][g] = result["result_for_r"]

    return A_buffer, r_buffer


def save_iteration(stream, iteration, arcs, assignments, metrics, elapsed, step=None, reference=None):
    pickle.dump(
        {
            "iteration_time": iteration,
            "Arc": arcs,
            "r": assignments,
            "lamda": lamda,
            "nu": nu,
            "Penalty_facter": PENALTY_FACTOR,
            "lagrange_dual_cost": metrics["dual_cost"],
            "lagrange_dual_penalty": metrics["Penalty_proportion"],
            "timecost": round(elapsed, 2),
            "step_size": step,
            "surrogate_reference": reference,
        },
        stream,
    )
    stream.flush()


def run_dio():
    global lamda, nu

    load_data()
    start = time.perf_counter()
    lamda = np.zeros((crew, worker, worker)).tolist()
    nu = np.zeros((crew, task)).tolist()

    initial = solve_initial_relaxation()
    arcs = initial["result_forall_A"]
    assignments = initial["result_forall_r"]
    baseline = lagrange_dual_function(lamda, nu, arcs, assignments)
    initial_seed = np.zeros((crew, worker, task), dtype=np.int8)
    if INITIAL_FIXED_TASKS:
        initial_seed[:, :, -INITIAL_FIXED_TASKS:] = 1

    previous_step = None
    previous_norm = None
    with open(OUTPUT_FILE, "wb") as stream:
        save_iteration(stream, 0, arcs, assignments, baseline, time.perf_counter() - start)
        print(f"Initialization | Surrogate value: {baseline['dual_cost']:.6f}")

        for k in range(MAX_DUAL_UPDATES):
            grad_lamda, grad_nu = surrogate_subgradient(assignments)
            norm = math.hypot(np.linalg.norm(grad_lamda), np.linalg.norm(grad_nu))
            if norm == 0:
                print("Stopped because the surrogate subgradient norm is zero.")
                break

            accepted_lamda, accepted_nu = lamda, nu
            value = baseline["dual_cost"]
            step = calculate_step_size(k, value, norm, previous_step, previous_norm)
            if not math.isfinite(step) or step <= 0:
                print("Stopped because the step size is nonpositive or nonfinite. Check the dual estimate.")
                break

            lamda = np.maximum(0, np.asarray(lamda) + step * grad_lamda).tolist()
            nu = (np.asarray(nu) + step * grad_nu).tolist()
            reference = lagrange_dual_function(lamda, nu, arcs, assignments)["dual_cost"]
            seed = initial_seed.tolist() if k == 0 else assignments
            accepted = False

            for time_limit in (SUBPROBLEM_TIME_LIMIT, EXTENDED_TIME_LIMIT):
                candidate = solve_sweep(seed, time_limit)
                if candidate is not None:
                    metrics = lagrange_dual_function(lamda, nu, *candidate)
                    candidate_value = metrics["dual_cost"]
                    print(
                        f"Iteration {k + 1} | Worker limit: {time_limit:g} s | "
                        f"Candidate: {candidate_value:.6f} | Reference: {reference:.6f}"
                    )
                    if candidate_value < reference:
                        arcs, assignments = candidate
                        baseline = metrics
                        previous_step, previous_norm = step, norm
                        elapsed = time.perf_counter() - start
                        save_iteration(stream, k + 1, arcs, assignments, baseline, elapsed, step, reference)
                        print(f"Accepted | Step size: {step:.8g} | Elapsed: {elapsed:.2f} s")
                        accepted = True
                        break

                if time_limit == SUBPROBLEM_TIME_LIMIT:
                    print("Surrogate improvement not found. Retrying with the extended time limit.")

            if not accepted:
                lamda, nu = accepted_lamda, accepted_nu
                print("Stopped because the extended sweep did not satisfy the surrogate optimality condition.")
                break

            multiplier_change = (
                np.linalg.norm(np.asarray(lamda) - np.asarray(accepted_lamda))
                + np.linalg.norm(np.asarray(nu) - np.asarray(accepted_nu))
            )
            print(f"Multiplier change: {multiplier_change:.8g}")
            if multiplier_change <= MULTIPLIER_TOLERANCE:
                print(f"Stopped because the multiplier change is at most {MULTIPLIER_TOLERANCE:g}.")
                break

    print(f"Final accepted surrogate value: {baseline['dual_cost']:.6f}")
    print(f"Total elapsed time: {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    run_dio()
