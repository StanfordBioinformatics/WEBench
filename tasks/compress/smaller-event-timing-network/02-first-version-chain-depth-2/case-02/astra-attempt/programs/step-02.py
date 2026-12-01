# WHY: BUILD — verify a symbolic normalization of the source weights and
# construct four equivalent clocks analytically. No recurrence is executed.
import numpy as np
import json
from sympy.ntheory.modular import crt

names = ["A","a","B","b","d","C","k","f","m","D","e","g","T","p","q"]
indices = np.array([3,1,9,4,6,16,11,2,17,12,15,5,8,13,7])
scales = np.array([1/32,4,8,1/16,4,1/8,32,16,2,8,1/8,1,1/4,1/2,2],
                  dtype=np.float64)
ix = {name:i for i,name in enumerate(names)}
normalized_W = scales[:,None] * W["W"][np.ix_(indices,indices)] / scales[None,:]
normalized_b = scales * W["b"][indices]
expected_W = np.zeros((15,15), dtype=np.float64)
expected_b = np.zeros(15, dtype=np.float64)

def equation(dst, terms, bias=0):
    for src, coeff in terms.items():
        expected_W[ix[dst],ix[src]] = coeff
    expected_b[ix[dst]] = bias

equation("A", {"A":1,"a":-11}, 1)
equation("a", {"A":1,"a":-11}, -8)
equation("B", {"B":1,"b":-8}, 1)
equation("b", {"B":1,"b":-8}, -5)
equation("d", {"B":-1,"b":8})
equation("C", {"C":1,"k":-9}, 1)
equation("k", {"C":1,"k":-9}, -6)
equation("f", {"C":-1,"k":9})
equation("m", {"a":1,"d":1}, -1)
equation("D", {"D":1,"e":-8,"m":1})
equation("e", {"D":1,"e":-8,"m":1}, -7)
equation("g", {"f":1,"e":1}, -1)
equation("T", {"T":1,"p":-7,"g":1})
equation("p", {"T":1,"p":-7,"g":1}, -6)
equation("q", {"f":1,"m":1}, -1)

assert np.array_equal(normalized_W, expected_W)
assert np.array_equal(normalized_b, expected_b)
unused = sorted(set(range(18)) - set(indices))
assert np.all(W["W"][np.ix_(indices,unused)] == 0)
assert np.all(W["V"][:,unused] == 0)
normalized_V = W["V"][:,indices] / scales[None,:]
expected_V = np.zeros((4,15), dtype=np.float64)
for row, name, amplitude in [(0,"p",3),(1,"g",4),(2,"m",5),(3,"q",1)]:
    expected_V[row,ix[name]] = amplitude
assert np.array_equal(normalized_V, expected_V)

# An autonomous pair with period P has the symbolic recurrence
# x' = relu(x - P*z + 1), z' = relu(x - P*z + 3-P).
# On its invariant integer cycle, x advances modulo P, and z marks x=P-1.
#
# Normalized source a has period 11; d and f are delayed markers
# of the period-8 and period-9 clocks. Conjunctions use CRT and one
# update delay. D and T count incoming pulses modulo 8 and 7.
periods = [44352, 6336, 88, 792]
amplitudes = [3,4,5,1]

def algebraic_clock_initial_state(source_initial):
    # Coordinate change of a supplied starting state, not a recurrence step.
    z = dict(zip(names, scales * source_initial[indices]))
    assert all(float(v).is_integer() for v in z.values())
    z = {n:int(v) for n,v in z.items()}
    assert 0 <= z["A"] < 11 and 0 <= z["B"] < 8 and 0 <= z["C"] < 9
    assert z["a"] == int(z["A"] == 10)
    assert z["b"] == int(z["B"] == 7)
    assert z["d"] == int(z["B"] == 0)
    assert z["k"] == int(z["C"] == 8)
    assert z["f"] == int(z["C"] == 0)
    assert 0 <= z["D"] < 8 and 0 <= z["T"] < 7
    assert all(z[n] == 0 for n in ("m","e","g","p","q"))

    r_a = 10 - z["A"]
    r_d = (-z["B"]) % 8
    r_f = (-z["C"]) % 9
    r_m = int(crt([11,8], [r_a,r_d])[0]) + 1
    assert 0 < r_m < 88
    r_e = r_m + (7-z["D"])*88 + 1
    assert 0 < r_e < 704
    r_g = int(crt([9,704], [r_f,r_e])[0]) + 1
    r_q = int(crt([9,88], [r_f,r_m])[0]) + 1
    r_p = r_g + (6-z["T"])*6336 + 1
    phases = [r_p,r_g,r_m,r_q]
    assert all(0 < r < P for r,P in zip(phases,periods))

    initial = np.zeros(8, dtype=np.float64)
    initial[::2] = [P-1-r for P,r in zip(periods,phases)]
    return initial, phases

target_W = np.zeros((8,8), dtype=np.float64)
target_b = np.zeros(8, dtype=np.float64)
target_V = np.zeros((4,8), dtype=np.float64)
for j,(P,amp) in enumerate(zip(periods,amplitudes)):
    i = 2*j
    target_W[i:i+2,i:i+2] = [[1,-P],[1,-P]]
    target_b[i:i+2] = [1,3-P]
    target_V[j,i+1] = amp

target_h0, main_phases = algebraic_clock_initial_state(W["h0"])
np.savez("/work/answer.npz", W=target_W, b=target_b, V=target_V,
         c=np.array(W["c"], dtype=np.float64), h0=target_h0)

# Independently chosen invariant-domain starting states exercise all event
# paths in short EXECUTE runs. They are not rolled-forward source states.
source_inputs = [np.array(W["h0"], copy=True)]
for A,B,C in [(5,3,2),(10,7,1),(10,0,7)]:
    values = dict(A=A, a=int(A==10), B=B, b=int(B==7), d=int(B==0),
                  C=C, k=int(C==8), f=int(C==0), m=0, D=7, e=0,
                  g=0, T=6, p=0, q=0)
    initial = np.zeros(18, dtype=np.float64)
    initial[indices] = np.array([values[n] for n in names]) / scales
    source_inputs.append(initial)

target_inputs = np.zeros((len(source_inputs),18), dtype=np.float64)
all_phases = []
for j,initial in enumerate(source_inputs):
    target_inputs[j,:8], phases = algebraic_clock_initial_state(initial)
    all_phases.append(phases)
np.save("/work/source_inputs.npy", np.array(source_inputs))
np.save("/work/target_inputs.npy", target_inputs)
with open("/work/design.json","w") as f:
    json.dump({"periods":periods, "phases":all_phases,
               "normalization_indices":indices.tolist(),
               "normalization_scales":scales.tolist()}, f, indent=2)

print("Exact normalized-weight identities verified.")
print("Clock periods:", periods)
print("Submitted h0:", target_h0)
print("Saved answer.npz and four paired EXECUTE starting states.")
