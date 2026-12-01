# WHY: PhaseCompression — verify a symbolic counter normalization and construct
# an analytic six-unit replacement. No recurrence is evaluated or fitted.
import numpy as np
from sympy.ntheory.modular import crt

names = ["a","pa","da","b","pb","u","C","pC","dC",
         "D","pD","dD","E","pE","uE","F","pF"]
ids = np.array([3,24,17,18,8,9,11,1,23,10,2,4,19,14,21,12,20])
scale = np.array([16,1/8,8,4,1/2,8,4,2,16,16,2,1/8,8,16,16,1,1/32])
ix = {n:i for i,n in enumerate(names)}
A = scale[:,None] * W["W"][np.ix_(ids,ids)] / scale[None,:]
bias = scale * W["b"][ids]
initial = scale * W["h0"][ids]

E = np.zeros_like(A)
eb = np.zeros_like(bias)
def equation(name, terms, constant=0):
    for key,value in terms.items():
        E[ix[name],ix[key]] = value
    eb[ix[name]] = constant

equation("a", {"a":1,"pa":-13}, 1)
equation("pa", {"a":1,"pa":-13}, -10)
equation("da", {"a":-1,"pa":13})
equation("b", {"b":1,"pb":-7}, 1)
equation("pb", {"b":1,"pb":-7}, -4)
equation("u", {"da":1,"pb":1}, -1)
equation("C", {"C":1,"pC":-6,"u":1})
equation("pC", {"C":1,"pC":-6,"u":1}, -5)
equation("dC", {"pC":1})
equation("D", {"D":1,"pD":-8,"dC":1})
equation("pD", {"D":1,"pD":-8,"dC":1}, -7)
equation("dD", {"pD":1})
equation("E", {"E":1,"pE":-5,"dD":1})
equation("pE", {"E":1,"pE":-5,"dD":1}, -4)
equation("uE", {"pE":1,"pb":1}, -1)
equation("F", {"F":1,"pF":-7,"uE":1})
equation("pF", {"F":1,"pF":-7,"uE":1}, -6)
assert np.array_equal(A,E) and np.array_equal(bias,eb)
outside = sorted(set(range(25))-set(ids))
assert not np.any(W["W"][np.ix_(ids,outside)])
assert np.all(initial == np.floor(initial))
q0 = dict(zip(names, initial.astype(int).tolist()))
assert all(q0[n] == 0 for n in
           ["pa","da","pb","u","pC","dC","pD","dD","pE","uE","pF"])

# General phase rule: an M-counter driven by period L and phase s
# emits with period M*L and phase s+(M-1-q0)*L+1.
# A one-step input delay adds one further step.
Pa, Pb = 13, 7
alignment, base_period = map(int, crt([Pa,Pb],
                                     [-q0["a"], Pb-1-q0["b"]]))
assert 0 < alignment < base_period-1
driver_phase = alignment + 1
L = base_period
periods, phases = [], []
for name, modulus, extra_delay in [("C",6,0),("D",8,1),("E",5,1)]:
    driver_phase += (modulus-1-q0[name])*L + 1 + extra_delay
    L *= modulus
    periods.append(L)
    phases.append(driver_phase)
    assert 0 < driver_phase < L

# Inductive event-count bound; delays and coincidences cannot increase counts.
T = int(W["check_steps"][0])
count_bound = (T + base_period - 1)//base_period
bounds = {}
for name,modulus in [("C",6),("D",8),("E",5),("F",7)]:
    count_bound = (q0[name]+count_bound)//modulus
    bounds[name] = count_bound
assert bounds["F"] == 0

# Oscillator invariant: p=relu(r-(L-2)), r in {0,...,L-1}.
# Its update advances r modulo L and emits a unit pulse once per period.
tw = np.zeros((6,6), dtype=np.float64)
tb = np.zeros(6, dtype=np.float64)
tv = np.zeros((4,6), dtype=np.float64)
th = np.zeros(6, dtype=np.float64)
for k,(L,s) in enumerate(zip(periods,phases)):
    r,p = 2*k,2*k+1
    tw[r,r] = tw[p,r] = 1
    tw[r,p] = tw[p,p] = -L
    tb[r],tb[p] = 1,3-L
    th[r] = L-1-s
tv[3,1] = 3
tv[2,3] = 2
tv[0,5] = 1
tc = W["c"].copy()
np.savez("/work/answer.npz", W=tw,b=tb,V=tv,c=tc,h0=th)
np.save("/work/candidate_start.npy", np.pad(th,(0,19))[None,:])
print("Normalized weight identities: exact")
print("Oscillator periods:", periods)
print("Target initial state:", th)
print("Event-count upper bounds:", bounds)
print("Saved /work/answer.npz")
