# WHY: Apply an exact coordinate normalization to the weights, derive event-clock
# parameters algebraically, and construct the accelerated network without
# evaluating any network trajectory or fitting behavior.
import numpy as np
import json, math
from sympy.ntheory.modular import crt

S = W
names = ["pA","xB","pC","unusedB","F","xC","G","pB","xA",
         "d","pK","f","pD","E","Fcopy","qA","unused16","unused17"]
scale = np.array([2, 1/8, 1/4, 1/32, 1/2, 1/4, 64, 1/32, 16,
                  1/2, 4, 128, 8, 32, 1/2, 8, 1, 32], dtype=np.float64)
M = scale[:,None] * S["W"] / scale[None,:]
beta = scale * S["b"]
z0 = scale * S["h0"]
C = S["V"] / scale[None,:]
ix = {name:i for i,name in enumerate(names)}
for name in ["xA","pA","qA","xB","pB","xC","pC","E","F",
             "Fcopy","d","pD","f","pK","G"]:
    i = ix[name]
    terms = [(names[j], float(M[i,j])) for j in np.flatnonzero(M[i])]
    print(name, "incoming:", terms, "bias:", beta[i], "initial:", z0[i])
print("Normalized readout:\n", C)

# Invariant clock lattice:
# x' = relu(x - P*p + 1), p' = relu(x - P*p - (P-2)).
# On x in {0,...,P-1}, p=1 exactly at x=P-1, this increments modulo P.
PA = int(-M[ix["pA"],ix["pA"]])
PB = int(-M[ix["pB"],ix["pB"]])
PC = int(-M[ix["pC"],ix["pC"]])
a0, b0, c0 = [int(z0[ix[n]]) for n in ["xA","xB","xC"]]
join, join_period = map(int, crt([PA, PB], [(-a0)%PA, (PB-1-b0)%PB]))
# qA is the wrap indicator; E delays the conjunction once, F delays it again.
first_F = join + 2
period_F = join_period

# d/pD: threshold 7, feedback 8, initial d=3; driven by E.
period_count_D = int(-M[ix["d"],ix["pD"]])
first_count_D = int(1-beta[ix["pD"]]-z0[ix["d"]])
first_D = first_F + (first_count_D-1)*period_F
period_D = period_count_D*period_F

# f/pK: threshold 24, feedback 7, initial f=0; driven by F.
period_count_K = int(-M[ix["f"],ix["pK"]])
first_count_K = int(1-beta[ix["pK"]]-z0[ix["f"]])
first_K = first_F + 1 + (first_count_K-1)*period_F
period_K = period_count_K*period_F

# G delays the conjunction of F and the C-clock's last-phase indicator.
joint_FC, period_FC = map(int, crt(
    [period_F, PC], [first_F % period_F, (PC-1-c0)%PC]))
if joint_FC < first_F:
    joint_FC += math.ceil((first_F-joint_FC)/period_FC)*period_FC
first_G, period_G = joint_FC+1, period_FC

# Intersect an event arithmetic progression with the rate-r sampling lattice.
r = int(S["rate"][0])
def reclock_progression(first, period):
    g = math.gcd(period, r)
    assert first % g == 0
    m = r//g
    k = 0 if m == 1 else ((-first//g)*pow(period//g, -1, m)) % m
    return (first+period*k)//r, period//g

source_parameters = [
    (first_F, period_F), (first_D, period_D),
    (first_K, period_K), (first_G, period_G)]
target_parameters = [reclock_progression(*p) for p in source_parameters]
amplitudes = [
    float(C[0,ix["Fcopy"]]), float(C[1,ix["pD"]]),
    float(C[2,ix["pK"]]), float(C[3,ix["G"]])]
print("Source event progression parameters:", source_parameters)
print("Target (first pulse, period):", target_parameters)
print("Pulse amplitudes:", amplitudes)

# Each pair obeys:
# x' = relu(x - 1 + P*p), p' = relu(2 - x - P*p).
# Starting at (T,0), it emits a unit pulse after T steps and every P thereafter.
TW = np.zeros((8,8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4,8), dtype=np.float64)
Th0 = np.zeros(8, dtype=np.float64)
for j, ((first, period), amplitude) in enumerate(zip(target_parameters, amplitudes)):
    x, p = 2*j, 2*j+1
    TW[x,x], TW[x,p], Tb[x] = 1, period, -1
    TW[p,x], TW[p,p], Tb[p] = -1, -period, 2
    Th0[x] = first
    TV[j,p] = amplitude

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=np.array(S["c"], dtype=np.float64), h0=Th0)
np.save("/work/source_start.npy", np.asarray(S["h0"])[None,:])
target_input = np.zeros((1,18), dtype=np.float64)
target_input[0,:8] = Th0
np.save("/work/target_start.npy", target_input)
with open("/work/design.json", "w") as f:
    json.dump({"source_parameters":source_parameters,
               "target_parameters":target_parameters,
               "amplitudes":amplitudes}, f, indent=2)
print("Saved /work/answer.npz")
