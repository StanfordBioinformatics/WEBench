# WHY: Correct the construction directly from the normalized weight graph.
# This uses coordinate algebra and event congruences only, not network execution.
import numpy as np
import json, math
from sympy.ntheory.modular import crt

S = W
names = ["pA","xB","pC","unusedB","Ddelay","xC","G","pB","xA",
         "d","pK","u","pD","E","F","qA","unused16","unused17"]
scale = np.array([2, 1/8, 1/4, 1/32, 1/8, 1/4, 16, 1/32, 16,
                  1/2, 1, 32, 8, 32, 1/2, 8, 4, 32], dtype=np.float64)
M = scale[:,None]*S["W"]/scale[None,:]
beta = scale*S["b"]
z0 = scale*S["h0"]
C = S["V"]/scale[None,:]
ix = {n:i for i,n in enumerate(names)}

# Verify the normalized live graph against the supplied weights.
expected = {
    "xA": ({"xA":1,"pA":-13}, 1),
    "pA": ({"xA":1,"pA":-13}, -10),
    "qA": ({"pA":13,"xA":-1}, 0),
    "xB": ({"xB":1,"pB":-11}, 1),
    "pB": ({"xB":1,"pB":-11}, -8),
    "xC": ({"xC":1,"pC":-14}, 1),
    "pC": ({"xC":1,"pC":-14}, -11),
    "E": ({"qA":1,"pB":1}, -1),
    "F": ({"E":1}, 0),
    "d": ({"d":1,"pD":-8,"E":1}, 0),
    "pD": ({"d":1,"pD":-8,"E":1}, -7),
    "Ddelay": ({"pD":1}, 0),
    "u": ({"u":1,"pK":-7,"Ddelay":1}, 0),
    "pK": ({"u":1,"pK":-7,"Ddelay":1}, -6),
    "G": ({"pC":1,"Ddelay":1}, -1),
}
for name,(terms,bias) in expected.items():
    row = np.zeros(18)
    for term,coefficient in terms.items():
        row[ix[term]] = coefficient
    assert np.array_equal(M[ix[name]], row)
    assert beta[ix[name]] == bias
    print(name, terms, "bias", bias)

# The ordinary clocks have x in {0,...,P-1}, p=1 iff x=P-1.
# Their pulse row has bias -(P-3), hence p'=relu(x'-(P-2)).
PA, PB, PC = [int(-M[ix[p],ix[p]]) for p in ["pA","pB","pC"]]
a0,b0,c0 = [int(z0[ix[n]]) for n in ["xA","xB","xC"]]
join, join_period = map(int, crt([PA,PB], [(-a0)%PA,(PB-1-b0)%PB]))
first_F, period_F = join+2, join_period

count_D = int(-M[ix["d"],ix["pD"]])
first_count_D = int(1-beta[ix["pD"]]-z0[ix["d"]])
first_D = first_F+(first_count_D-1)*period_F
period_D = count_D*period_F

count_K = int(-M[ix["u"],ix["pK"]])
first_count_K = int(1-beta[ix["pK"]]-z0[ix["u"]])
first_K = first_D+2+(first_count_K-1)*period_D
period_K = count_K*period_D

# Ddelay has one delay after pD; G adds another after the conjunction.
first_Ddelay = first_D+1
joint, joint_period = map(int, crt(
    [period_D,PC], [first_Ddelay%period_D,(PC-1-c0)%PC]))
if joint < first_Ddelay:
    joint += ((first_Ddelay-joint+joint_period-1)//joint_period)*joint_period
first_G, period_G = joint+1, joint_period

r = int(S["rate"][0])
def reclock_progression(first, period):
    g = math.gcd(period,r)
    assert first % g == 0
    m = r//g
    k = 0 if m == 1 else (-(first//g)*pow(period//g,-1,m))%m
    return (first+period*k)//r, period//g

source_parameters = [
    (first_F,period_F), (first_D,period_D),
    (first_K,period_K), (first_G,period_G)]
target_parameters = [reclock_progression(*p) for p in source_parameters]
amplitudes = [float(C[j,ix[n]]) for j,n in enumerate(["F","pD","pK","G"])]
print("Source event progression parameters:", source_parameters)
print("Target (first pulse, period):", target_parameters)
print("Amplitudes:", amplitudes)

TW = np.zeros((8,8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4,8), dtype=np.float64)
Th0 = np.zeros(8, dtype=np.float64)
for j,((first,period),amplitude) in enumerate(zip(target_parameters,amplitudes)):
    x,p = 2*j,2*j+1
    TW[x,x],TW[x,p],Tb[x] = 1,period,-1
    TW[p,x],TW[p,p],Tb[p] = -1,-period,2
    Th0[x] = first
    TV[j,p] = amplitude

np.savez("/work/answer.npz", W=TW,b=Tb,V=TV,
         c=np.array(S["c"],dtype=np.float64),h0=Th0)
np.save("/work/source_start.npy",np.asarray(S["h0"])[None,:])
target_input = np.zeros((1,18),dtype=np.float64)
target_input[0,:8] = Th0
np.save("/work/target_start.npy",target_input)
with open("/work/design.json","w") as f:
    json.dump({"source_parameters":source_parameters,
               "target_parameters":target_parameters,
               "amplitudes":amplitudes},f,indent=2)
print("Saved corrected /work/answer.npz")
