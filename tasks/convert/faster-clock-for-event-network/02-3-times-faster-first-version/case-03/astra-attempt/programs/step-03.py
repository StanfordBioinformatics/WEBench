# WHY: Derive event phases from the normalized weight mechanism using CRT,
# then write three independent two-unit timers. No network is evaluated.
import json, math
import numpy as np
from sympy.ntheory.modular import crt

N = np.load("/work/normalized_weights.npz")
S = np.load("/work/source_arrays.npz")
rate = int(S["rate"][0])

def coincide(periods, phases):
    phase, period = crt(periods, phases)
    return int(period), int(phase)

def select_events(period, first_phase, modulus, initial_count):
    # The (modulus-initial_count)-th input event triggers a pulse one step later.
    first = first_phase + (modulus-initial_count-1)*period + 1
    new_period = modulus*period
    assert 0 < first < new_period
    return new_period, first

def sample_clock(period, phase, r):
    g = math.gcd(period, r)
    assert phase % g == 0
    new_period = period//g
    new_phase = ((phase//g)*pow(r//g, -1, new_period)) % new_period
    return new_period, new_phase

base_periods = [int(-N["W"][i,i+1]) for i in [0,2,4]]
base_phases = [L-1-int(N["h0"][i]) for L,i in zip(base_periods,[0,2,4])]
assert base_periods == [13,11,7]

E_period, coincidence_phase = coincide(base_periods[:2], base_phases[:2])
E_phase = coincidence_phase + 1
assert E_phase < E_period

A_period, A_phase = select_events(
    E_period, E_phase, int(-N["W"][7,8]), int(N["h0"][7])
)

G_period, coincidence_phase = coincide(
    [A_period, base_periods[2]], [A_phase, base_phases[2]]
)
assert coincidence_phase >= A_phase
G_phase = coincidence_phase + 1
D_period, D_phase = G_period, G_phase + 1
B_period, B_phase = select_events(
    G_period, G_phase, int(-N["W"][11,12]), int(N["h0"][11])
)

source_clocks = [(B_period,B_phase),(D_period,D_phase),(E_period,E_phase)]
target_clocks = [sample_clock(L,a,rate) for L,a in source_clocks]

TW = np.zeros((6,6),dtype=np.float64)
Tb = np.zeros(6,dtype=np.float64)
TV = np.zeros((4,6),dtype=np.float64)
Th = np.zeros(6,dtype=np.float64)
Tc = np.array(S["c"],dtype=np.float64)

for j, ((L,a), source_unit) in enumerate(zip(target_clocks,[12,10,6])):
    k = 2*j
    # Invariant: x in {0,...,L-1}, p = 1 exactly when x=L-1.
    # Update: x'=relu(x-L*p+1), p'=relu(x-L*p+3-L).
    TW[k:k+2,k:k+2] = [[1,-L],[1,-L]]
    Tb[k:k+2] = [1,3-L]
    Th[k:k+2] = [(L-1-a)%L, int(a==0)]
    TV[j,k+1] = N["V"][j,source_unit]

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV, c=Tc, h0=Th)
manifest = {
    "source_base_periods": base_periods,
    "source_base_phases": base_phases,
    "source_E": [E_period,E_phase],
    "source_A": [A_period,A_phase],
    "source_G": [G_period,G_phase],
    "source_output_clocks_B_D_E": source_clocks,
    "target_output_clocks_B_D_E": target_clocks,
    "fourth_output": "constant: E[t] <= p13[t-1], and p13 cannot pulse consecutively",
}
with open("/work/design.json","w") as f:
    json.dump(manifest,f,indent=2)
print(json.dumps(manifest,indent=2))
for name, arr in [("W",TW),("b",Tb),("V",TV),("c",Tc),("h0",Th)]:
    print(name,arr)
