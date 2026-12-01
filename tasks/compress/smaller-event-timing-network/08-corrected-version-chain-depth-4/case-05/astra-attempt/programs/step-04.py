# WHY: Compile verified clock/AND/counter motifs into four independent clocks,
# using weight identities and timing formulas, not network executions or fitting.
import numpy as np
from sympy.ntheory.modular import crt

N = np.load("/work/normalized_weights.npz")
A, b, hn, R = N["W"], N["b"], N["h0"], N["V"]
names = list(N["names"])
ix = {str(n): i for i,n in enumerate(names)}

def verify_row(name, terms, bias):
    expected = np.zeros(len(names))
    for key,value in terms.items():
        expected[ix[key]] = value
    assert np.array_equal(A[ix[name]], expected)
    assert b[ix[name]] == bias

def base_clock(x,p):
    P = int(-A[ix[p],ix[p]])
    verify_row(x,{x:1,p:-P},1)
    verify_row(p,{x:1,p:-P},3-P)
    r = int(hn[ix[x]])
    assert hn[ix[x]] == r and 0 <= r < P-1 and hn[ix[p]] == 0
    return P, P-1-r

def pulse_counter(x,p,drive,timing):
    P,phi = timing
    K = int(-A[ix[p],ix[p]])
    verify_row(x,{x:1,p:-K,drive:1},0)
    verify_row(p,{x:1,p:-K,drive:1},1-K)
    r = int(hn[ix[x]])
    assert hn[ix[x]] == r and 0 <= r < K and hn[ix[p]] == 0
    assert P >= 2
    # A modulus-K counter with initial count r needs K-r input pulses.
    Q = K*P
    psi = phi+(K-r-1)*P+1
    assert 0 < psi < Q
    return Q,psi

ta = base_clock("a","pa")
tb = base_clock("b","pb")
verify_row("z",{"pa":1,"pb":1},-1)
assert hn[ix["z"]] == 0
residue, modulus = crt([ta[0],tb[0]],[ta[1],tb[1]])
tz = (int(modulus),int(residue)+1)
assert 0 < tz[1] < tz[0]
tu = pulse_counter("u","pu","z",tz)
tv = pulse_counter("v","pv","pu",tu)
verify_row("d",{"pv":1},0)
assert hn[ix["d"]] == 0
td = (tv[0],tv[1]+1)
assert td[1] < td[0]
tw = pulse_counter("w","pw","d",td)
tq = pulse_counter("q","pq","pw",tw)

observed = ["z","pq","pu","pw"]
timings = [tz,tq,tu,tw]
Wt = np.zeros((8,8), dtype=np.float64)
bt = np.zeros(8, dtype=np.float64)
Vt = np.zeros((4,8), dtype=np.float64)
ht = np.zeros(8, dtype=np.float64)
for j,(name,(P,phi)) in enumerate(zip(observed,timings)):
    assert np.count_nonzero(R[j]) == 1 and R[j,ix[name]] != 0
    x,p = 2*j,2*j+1
    Wt[x,x] = Wt[p,x] = 1
    Wt[x,p] = Wt[p,p] = -P
    bt[x],bt[p] = 1,3-P
    ht[x] = P-1-phi
    Vt[j,p] = R[j,ix[name]]
    print(f"Output {j}: period={P}, phase={phi}, gain={Vt[j,p]:g}, initial clock={ht[x]:g}")

np.savez("/work/answer.npz", W=Wt,b=bt,V=Vt,c=N["c"].copy(),h0=ht)
S = np.load("/work/source_weights.npz")
np.save("/work/source_initial.npy", S["h0"][None,:])
np.save("/work/target_initial.npy", np.pad(ht,(0,25-8))[None,:])
np.savez("/work/clock_parameters.npz",
         periods=np.array([t[0] for t in timings]),
         phases=np.array([t[1] for t in timings]))
print("Saved /work/answer.npz")
