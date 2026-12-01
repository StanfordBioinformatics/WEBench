# WHY: Verify a weight-level change of coordinates, solve clock congruences,
# and write the analytically derived network. No trajectory is evaluated.
import numpy as np
from sympy.ntheory.modular import crt
from math import gcd
import json

names = ["a","pa","ea","b","pb","eb","d","pd","ed","q","u","p","v","r","z"]
idx = np.array([3,12,7,14,5,0,11,4,13,10,1,6,8,9,2])
sc = np.array([32,1,2,16,0.25,0.25,2,8,1/16,32,32,1/8,1/8,1/2,16],
              dtype=np.float64)
M = sc[:,None] * W["W"][np.ix_(idx,idx)] / sc[None,:]
beta = sc * W["b"][idx]
initial = sc * W["h0"][idx]
readout = W["V"][:,idx] / sc[None,:]

# Canonical recurrences: each specified affine expression is followed by ReLU.
rules = [
    ({"a":1, "pa":-7}, 1),
    ({"a":1, "pa":-7}, -4),
    ({"a":-1, "pa":7}, 0),
    ({"b":1, "pb":-11}, 1),
    ({"b":1, "pb":-11}, -8),
    ({"b":-1, "pb":11}, 0),
    ({"d":1, "pd":-12}, 1),
    ({"d":1, "pd":-12}, -9),
    ({"d":-1, "pd":12}, 0),
    ({"pa":1, "pb":1}, -1),
    ({"u":1, "p":-7, "q":1}, 0),
    ({"u":1, "p":-7, "q":1}, -6),
    ({"v":1, "r":-7, "p":1}, 0),
    ({"v":1, "r":-7, "p":1}, -6),
    ({"r":1, "ed":1}, -1),
]
expected = np.zeros((15,15), dtype=np.float64)
expected_b = np.zeros(15, dtype=np.float64)
for i, (terms, bias) in enumerate(rules):
    for name, coefficient in terms.items():
        expected[i,names.index(name)] = coefficient
    expected_b[i] = bias
assert np.array_equal(M, expected)
assert np.array_equal(beta, expected_b)
assert np.array_equal(initial, [1,0,0,6,0,0,1,0,0,0,2,0,2,0,0])
expected_readout = np.zeros((4,15))
for j, name, amplitude in [(0,"p",3),(1,"r",4),(2,"z",4),(3,"q",2)]:
    expected_readout[j,names.index(name)] = amplitude
assert np.array_equal(readout, expected_readout)
print("Canonical weight, bias, initial-coordinate, and readout identities verified.")

# Oscillator invariant: x is an integer in [0,P-1],
# pulse = max(x-(P-2),0), and x advances modulo P.
Pa, Pb, Pd = 7, 11, 12
phase_a = Pa - 1 - int(initial[names.index("a")])
phase_b = Pb - 1 - int(initial[names.index("b")])
phase_ed = (Pd - int(initial[names.index("d")])) % Pd
coincidence, q_period = map(int, crt([Pa,Pb], [phase_a,phase_b]))
q_phase = (coincidence + 1) % q_period

# Counter invariant: u-7*p is the accumulated input-event count modulo 7.
p_period = 7*q_period
p_phase = (q_phase + 1 + (6-int(initial[names.index("u")]))*q_period) % p_period
r_period = 7*p_period
r_phase = (p_phase + 1 + (6-int(initial[names.index("v")]))*p_period) % r_period
coincidence, z_period = map(int, crt([r_period,Pd], [r_phase,phase_ed]))
z_phase = (coincidence + 1) % z_period

source_clocks = [(p_period,p_phase), (r_period,r_phase),
                 (z_period,z_phase), (q_period,q_phase)]
rate = int(W["rate"][0])
target_clocks = []
for period, phase in source_clocks:
    g = gcd(period,rate)
    assert phase % g == 0
    new_period = period//g
    new_phase = ((phase//g)*pow(rate//g,-1,new_period)) % new_period
    target_clocks.append((new_period,new_phase))

A = np.zeros((8,8), dtype=np.float64)
bias = np.zeros(8, dtype=np.float64)
C = np.zeros((4,8), dtype=np.float64)
init = np.zeros(8, dtype=np.float64)
amplitudes = [3,4,4,2]
for j, (period,phase) in enumerate(target_clocks):
    i = 2*j
    A[i:i+2,i:i+2] = [[1,-period],[1,-period]]
    bias[i:i+2] = [1,3-period]
    init[i:i+2] = [period-1-phase, int(phase == 0)]
    C[j,i+1] = amplitudes[j]

np.savez("/work/answer.npz", W=A, b=bias, V=C,
         c=np.array(W["c"],dtype=np.float64), h0=init)
np.save("/work/source_initial.npy", np.array(W["h0"],copy=True)[None,:])
target_input = np.zeros((1,15), dtype=np.float64)
target_input[0,:8] = init
np.save("/work/target_initial.npy", target_input)
with open("/work/clock_derivation.json","w") as f:
    json.dump({"source_clocks":source_clocks, "target_clocks":target_clocks,
               "amplitudes":amplitudes},f,indent=2)
print("Source (period, residue):", source_clocks)
print("Target (period, residue):", target_clocks)
print("Target initial state:", init)
print("Wrote /work/answer.npz")
