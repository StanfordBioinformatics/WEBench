# WHY: Apply a positive diagonal coordinate change to the supplied weights only.
from fractions import Fraction as F
names = [
    "E_pulse", "A_delay4", "A_delay2_copy", "F_count", "D_pulse",
    "A_delay2", "F_pulse", "B_count", "F_input", "B_reset",
    "A_delay5", "C_pulse", "A_pulse", "A_count", "E_count",
    "B_pulse", "output0_gate", "A_reset", "D_input", "D_count",
    "C_count", "A_delay3", "C_input"
]
s = list(map(F, [
    "1/2", "4", "1/16", "1/16", "1/4", "1/2", "32",
    "1/2", "1/2", "1/2", "1/4", "1/4", "2", "1", "8",
    "1", "1/32", "1", "8", "32", "2", "1/4", "1/2"
]))
for i in range(23):
    terms = [(names[j], str(s[i]*F(float(W["W"][i,j]))/s[j]))
             for j in range(23) if W["W"][i,j] != 0]
    bias = s[i]*F(float(W["b"][i]))
    initial = s[i]*F(float(W["h0"][i]))
    print(f"{names[i]}' = relu({terms}; bias={bias}); supplied initial={initial}")
print("Normalized readouts:")
for k in range(4):
    terms = [(names[j], str(F(float(W["V"][k,j]))/s[j]))
             for j in range(23) if W["V"][k,j] != 0]
    print(k, terms, "offset", F(float(W["c"][k])))
