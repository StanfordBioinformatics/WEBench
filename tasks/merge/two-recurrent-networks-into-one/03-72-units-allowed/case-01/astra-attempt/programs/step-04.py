# WHY: Build a shared-state GRU by an algebraic small-signal reduction, and generate public-law test inputs.
import numpy as np
import scipy.linalg as la
p = np.load("/work/linear_parts.npz")
j = np.load("/work/joint_linear.npz")
R = j["reach_basis"][:,:16]
scale = 1e-3
H = 72
out = dict(W_ih=np.zeros((3*H,8)), W_hh=np.zeros((3*H,H)),
           b_ih=np.zeros(3*H), b_hh=np.zeros(3*H),
           V=np.zeros((8,H)), c=np.r_[W["A_c"],W["B_c"]].astype(np.float64))
# First 16 states hold scale times the shared reduced linear coordinates.
out["b_ih"][:16] = 100.0
out["b_ih"][H:H+16] = -100.0
out["W_ih"][2*H:2*H+16] = scale*(R.T@j["D"])
out["W_hh"][2*H:2*H+16,:16] = R.T@j["M"]@R
out["b_ih"][2*H:2*H+16] = scale*(R.T@j["f"])
for si,s in enumerate(["A","B"]):
    li,ni = p[s+"_lin"],p[s+"_non"]
    localR=R[si*48:(si+1)*48]/scale
    dst=np.arange(16+si*16,32+si*16)
    for g in range(3):
        oldrows=g*64+ni
        rows=g*H+dst
        out["W_ih"][rows]=W[s+"_W_ih"][oldrows]
        out["b_ih"][rows]=W[s+"_b_ih"][oldrows]
        out["b_hh"][rows]=W[s+"_b_hh"][oldrows]
        out["W_hh"][np.ix_(rows,np.arange(16))]=W[s+"_W_hh"][np.ix_(oldrows,li)]@localR
        out["W_hh"][np.ix_(rows,dst)]=W[s+"_W_hh"][np.ix_(oldrows,ni)]
    out["V"][si*4:(si+1)*4,:16]=W[s+"_V"][:,li]@localR
    out["V"][np.ix_(np.arange(si*4,(si+1)*4),dst)]=W[s+"_V"][:,ni]
np.savez("/work/shared_linear.npz",**out)
np.savez("/work/answer.npz",**out)
print("Shared linear realization residual:",la.norm(j["M"]@R-R@(R.T@j["M"]@R)))
print("Largest submitted magnitude:",max(np.max(abs(v)) for v in out.values()))

rng=np.random.default_rng(908217)
X=np.zeros((160,256,8),dtype=np.float64)
for a in X:
    for c in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            a[t:min(t+length,256),c]=rng.integers(-64,65)/64
            t+=length
    for c in range(3,6):
        amp=int(rng.integers(16,65))
        a[:,c]=rng.integers(-amp,amp+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            amp=int(rng.integers(32,65))*rng.choice([-1,1])/64
            typ=rng.random()
            a[t:min(t+length,256),6]=amp
            a[t:min(t+length,256),7]=amp*(1 if typ<.5 else (-1 if typ<.75 else 0))
            t+=length
        else:
            t+=1
np.save("/work/test_inputs.npy",X)
np.save("/work/test_first5.npy",X[:5])
print("Saved candidate and 160 independent public-law input sequences.")
