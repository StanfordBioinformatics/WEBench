# WHY: Verify the source's normalized recurrence directly against its weights,
# then rebuild using the corrected coincidence dependency. No trajectory fitting
# or network execution is performed.
import numpy as np
from sympy.ntheory.modular import crt
from math import gcd
import shutil

S = W
names = ["q9","p9","q11","p11","q7","p7","r9","r7",
         "d","Q1","P1","z","Q2","P2","g0","g3"]
indices = np.array([3,1,2,9,4,13,5,19,15,20,0,8,11,10,7,16])
scales = np.array([2,4,32,1,1/16,1/32,1,16,1,32,1/16,2,1/32,1,1/8,1/2])
ix = {name: i for i, name in enumerate(names)}
normalized_W = scales[:,None] * S["W"][np.ix_(indices,indices)] / scales[None,:]
normalized_b = scales * S["b"][indices]
normalized_h0 = scales * S["h0"][indices]
normalized_V = S["V"][:,indices] / scales[None,:]

outside = sorted(set(range(21)) - set(indices))
assert np.count_nonzero(S["W"][np.ix_(indices,outside)]) == 0
assert np.count_nonzero(S["V"][:,outside]) == 0

expected_W = np.zeros((16,16))
expected_b = np.zeros(16)
def row(name, coefficients, bias=0):
    for key, value in coefficients.items():
        expected_W[ix[name], ix[key]] = value
    expected_b[ix[name]] = bias

for q,p,N in [("q9","p9",9),("q11","p11",11),("q7","p7",7)]:
    row(q, {q:1,p:-N}, 1)
    row(p, {q:1,p:-N}, 3-N)
row("r9", {"q9":-1,"p9":9})
row("r7", {"q7":-1,"p7":7})
row("d", {"r9":1,"p11":1}, -1)
row("Q1", {"Q1":1,"P1":-5,"d":1})
row("P1", {"Q1":1,"P1":-5,"d":1}, -4)
row("z", {"P1":1})
row("Q2", {"Q2":1,"P2":-5,"z":1})
row("P2", {"Q2":1,"P2":-5,"z":1}, -4)
row("g0", {"d":1,"r7":1}, -1)
row("g3", {"P1":1,"r7":1}, -1)
assert np.array_equal(normalized_W, expected_W)
assert np.array_equal(normalized_b, expected_b)

expected_V = np.zeros((4,16))
for j,name,amp in [(0,"g0",5),(1,"z",3),(2,"P2",1),(3,"g3",4)]:
    expected_V[j,ix[name]] = amp
assert np.array_equal(normalized_V, expected_V)
expected_initial = np.zeros(16)
for name, value in [("q9",4),("q11",3),("q7",3),("Q1",1),("Q2",1)]:
    expected_initial[ix[name]] = value
assert np.array_equal(normalized_h0, expected_initial)

# Event-calendar algebra for the verified mechanism.
def coincide(a, b):
    phase, period = crt([a[0], b[0]], [a[1], b[1]])
    return int(period), int(phase)
def delay(a):
    return a[0], a[1]+1
def divide(a, modulus, initial_count):
    period, phase = a
    return modulus*period, phase + (modulus-initial_count-1)*period + 1

r9 = (9, int(-normalized_h0[ix["q9"]]) % 9)
p11 = (11, int(10-normalized_h0[ix["q11"]]) % 11)
r7 = (7, int(-normalized_h0[ix["q7"]]) % 7)
driver = delay(coincide(r9, p11))
counter1 = divide(driver, 5, int(normalized_h0[ix["Q1"]]))
delayed1 = delay(counter1)
counter2 = divide(delayed1, 5, int(normalized_h0[ix["Q2"]]))
source_calendars = [
    delay(coincide(driver, r7)),
    delayed1,
    counter2,
    delay(coincide(counter1, r7)),
]

rate = int(S["rate"][0])
target_calendars = []
for period, phase in source_calendars:
    assert 0 <= phase < period
    g = gcd(rate, period)
    assert phase % g == 0
    new_period = period // g
    new_phase = (phase // g) * pow(rate // g, -1, new_period) % new_period
    target_calendars.append((new_period, new_phase))

TW = np.zeros((8,8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4,8), dtype=np.float64)
Th0 = np.zeros(8, dtype=np.float64)
for j, ((period, phase), amplitude) in enumerate(zip(target_calendars, [5,3,1,4])):
    q, p = 2*j, 2*j+1
    TW[q,q] = TW[p,q] = 1
    TW[q,p] = TW[p,p] = -period
    Tb[q], Tb[p] = 1, 3-period
    Th0[q], Th0[p] = period-1-phase, float(phase == 0)
    TV[j,p] = amplitude

shutil.copyfile("/work/answer.npz", "/work/incorrect_gate_draft.npz")
np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=np.array(S["c"], dtype=np.float64), h0=Th0)
padded = np.zeros((1,21), dtype=np.float64)
padded[0,:8] = Th0
np.save("/work/target_start.npy", padded)
print("Exact normalized recurrence, readout, and initial-state checks passed.")
print("Source calendars:", source_calendars)
print("Target calendars:", target_calendars)
print("Target h0:", Th0)
