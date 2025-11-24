import pandas as pd
import numpy as np
import pulp

# ============================================================
# LOAD & CLEAN DATA
# ============================================================

df = pd.read_csv("Totals.csv")
df.columns = df.columns.str.strip().str.replace("\ufeff", "")

# Convert date column and extract weekday
df["Day"] = pd.to_datetime(df["Day"], errors="coerce")
df["Weekday"] = df["Day"].dt.day_name()

# Identify all time columns
time_cols = [c for c in df.columns if ("AM" in c or "PM" in c)]

# Convert time label → 24-hour integer
def time_to_hour(t):
    h, rest = t.split(":")
    h = int(h)
    if "PM" in t and h != 12:
        h += 12
    if "AM" in t and h == 12:
        h = 0
    return h

hour_map = {col: time_to_hour(col) for col in time_cols}

# Convert numeric ridership values
for col in time_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")


# ============================================================
# BUILD WEEKDAY-AVERAGE RIDERSHIP PROFILE
# ============================================================

weekday_ridership = {}

for wd in df["Weekday"].dropna().unique():
    subset = df[df["Weekday"] == wd]
    weekday_ridership[wd] = {}

    for col in time_cols:
        hr = hour_map[col]
        avg = subset[col].mean()
        weekday_ridership[wd][hr] = 0 if np.isnan(avg) else round(float(avg), 2)

print("\n=== WEEKDAY RIDERSHIP (AVERAGES) ===")
print(weekday_ridership)


# ============================================================
# BUILD A 168-HOUR WEEKLY DEMAND VECTOR
# ============================================================

weekdays_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]

T = range(168)
R = {}

for t in T:
    wd = weekdays_order[t // 24]   # day name
    hr = t % 24
    R[t] = weekday_ridership.get(wd, {}).get(hr, 0)

print("\n=== SAMPLE OF HOURLY DEMAND VECTOR ===")
print({t: R[t] for t in range(24)})


# ============================================================
# OPTIMIZATION MODEL
# ============================================================

employees = ["M1","M2","M3","M4","M5","M6","M7","M8"]
vehicles  = ["V1","V2","V3","V4"]

FT = ["M1","M2","M3","M4"]
PT = ["M5","M6","M7","M8"]

WAGE = 20
OT_MULT = 1.5
GAS = 3.20

MPG  = {"V1":6, "V2":7, "V3":7, "V4":14}
tank = {"V1":55, "V2":55, "V3":55, "V4":31}

loop_distance   = 2.5727
loops_per_hour  = 3
miles_per_hour  = loop_distance * loops_per_hour
fuel_cost       = {v: (miles_per_hour / MPG[v]) * GAS for v in vehicles}

effective_cap = {
    "V1": 32,   # shuttle bus
    "V2": 25,   # shuttle bus
    "V3": 25,   # shuttle bus
    "V4": 8     # van
}


# ============================================================
# DECISION VARIABLES
# ============================================================

y  = pulp.LpVariable.dicts("y",  (employees, T), 0, 1, "Binary")
z  = pulp.LpVariable.dicts("z",  (employees, T), 0, 1, "Binary")
x  = pulp.LpVariable.dicts("x",  (employees, vehicles, T), 0, 1, "Binary")
OT = pulp.LpVariable.dicts("OT", employees, lowBound=0)

model = pulp.LpProblem("Weekly_Shuttle_Optimization", pulp.LpMinimize)

# ============================================================
# OBJECTIVE FUNCTION
# ============================================================

model += (
    pulp.lpSum(WAGE * y[e][t] for e in employees for t in T)
    + pulp.lpSum((OT_MULT - 1) * WAGE * OT[e] for e in employees)
    + pulp.lpSum(x[e][v][t] * fuel_cost[v] for e in employees for v in vehicles for t in T)
)


# ============================================================
# CONSTRAINTS
# ============================================================

# Weekly hour limits
for e in FT: model += pulp.lpSum(y[e][t] for t in T) <= 60
for e in PT: model += pulp.lpSum(y[e][t] for t in T) <= 40

# Overtime definition
for e in employees:
    model += OT[e] >= pulp.lpSum(y[e][t] for t in T) - 40

# Employee assigned to exactly one vehicle or off
for e in employees:
    for t in T:
        model += y[e][t] == pulp.lpSum(x[e][v][t] for v in vehicles)

# Max 1 driver per vehicle per hour
for v in vehicles:
    for t in T:
        model += pulp.lpSum(x[e][v][t] for e in employees) <= 1

# M7, M8 cannot drive big vehicles
for e in ["M7","M8"]:
    for v in ["V1","V2","V3"]:
        for t in T:
            model += x[e][v][t] == 0

# Demand satisfaction
for t in T:
    model += pulp.lpSum(
        x[e][v][t] * effective_cap[v]
        for e in employees for v in vehicles
    ) >= R[t]

# Minimal shift length & max shifts per day
for e in employees:
    for t in T:
        prev = 167 if t == 0 else t - 1

        # new shift indicator
        model += z[e][t] >= y[e][t] - y[e][prev]
        model += z[e][t] <= y[e][t]

        # shifts last >= 3 hours
        model += pulp.lpSum(y[e][(t+i) % 168] for i in range(3)) >= 3 * z[e][t]

        # max 10 consecutive hours
        model += pulp.lpSum(y[e][(t+i) % 168] for i in range(11)) <= 10

        # max 1 shift per 8 hours
        model += pulp.lpSum(z[e][(t+i) % 168] for i in range(8)) <= 1


# ============================================================
# SOLVE
# ============================================================

model.solve(pulp.PULP_CBC_CMD(msg=1))


# ============================================================
# EXTRACT RESULTS
# ============================================================

driver_assignments = []
vehicle_hours = {v:0 for v in vehicles}
fuel_used     = {v:0 for v in vehicles}
labor_hours   = {e:0 for e in employees}

for t in T:
    for e in employees:
        if pulp.value(y[e][t]) > 0.5:
            labor_hours[e] += 1

    for v in vehicles:
        if sum(pulp.value(x[e][v][t]) for e in employees) > 0.5:
            vehicle_hours[v] += 1
            fuel_used[v] += miles_per_hour / MPG[v]

        for e in employees:
            if pulp.value(x[e][v][t]) > 0.5:
                driver_assignments.append((t, e, v))

driver_assignments.sort()

output = {
    "objective_value": float(pulp.value(model.objective)),
    "driver_assignments": driver_assignments,
    "vehicle_hours": vehicle_hours,
    "fuel_used": fuel_used,
    "labor_hours": labor_hours,
    "overtime_hours": {e: max(0, labor_hours[e] - 40) for e in employees}
}

print("\n========== OPTIMIZATION RESULT ==========")
print(output)
