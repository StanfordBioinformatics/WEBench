# WHY: Construct a 79-active-unit merge using only a linear-system intertwiner derived from source weights.
import numpy as np
import scipy.linalg as la
D=np.load("/work/sources.npz"); Q=np.load("/work/blocks.npz")
EA,UA=la.eig(Q["A_F"]); EB,UB=la.eig(Q["B_F"])
WA=la.inv(UA); WB=la.inv(UB)
JA=np.column_stack((Q["A_G"],Q["A_d"]))
JB=np.column_stack((Q["B_G"],Q["B_d"]))
MA=WA@JA; MB=WB@JB
activeA=np.flatnonzero(np.linalg.norm(MA,axis=1)>1e-8)
activeB=np.flatnonzero(np.linalg.norm(MB,axis=1)>1e-8)
assert len(activeA)==len(activeB)==16
T=np.zeros((49,49),dtype=complex)
matches=[]
for a in activeA:
    b=activeB[np.argmin(abs(EB[activeB]-EA[a]))]
    alpha=np.vdot(MA[a],MB[b])/np.vdot(MA[a],MA[a])
    T+=alpha*np.outer(UB[:,b],WA[a])
    matches.append((int(a),int(b),float(abs(EA[a]-EB[b]))))
assert len(set(b for a,b,e in matches))==16
print("Matched modes",matches)
print("imaginary map residual",np.linalg.norm(T.imag))
T=T.real
print("map singular values",la.svdvals(T)[:18])
print("intertwining residual",la.norm(T@Q["A_F"]-Q["B_F"]@T))
print("forcing residual",la.norm(T@JA-JB))
np.save("/work/B_from_A.npy",T)

H=80
I=np.zeros((3,H,8)); R=np.zeros((3,H,H))
bi=np.zeros((3,H)); bh=np.zeros((3,H))
V=np.zeros((8,H)); c=np.r_[D["A_c"],D["B_c"]]
I[:,:64]=D["A_W_ih"].reshape(3,64,8)
R[:,:64,:64]=D["A_W_hh"].reshape(3,64,64)
bi[:,:64]=D["A_b_ih"].reshape(3,64)
bh[:,:64]=D["A_b_hh"].reshape(3,64)
LA=Q["A_lin"]; LB=Q["B_lin"]; NB=Q["B_non"]
extra=np.arange(64,79)
RI=D["B_W_ih"].reshape(3,64,8)
RR=D["B_W_hh"].reshape(3,64,64)
for g in range(3):
    I[g,extra]=RI[g,NB]
    bi[g,extra]=D["B_b_ih"].reshape(3,64)[g,NB]
    bh[g,extra]=D["B_b_hh"].reshape(3,64)[g,NB]
    R[g][np.ix_(extra,LA)]=RR[g][np.ix_(NB,LB)]@T
    R[g][np.ix_(extra,extra)]=RR[g][np.ix_(NB,NB)]
V[:4,:64]=D["A_V"]
V[4:,LA]=D["B_V"][:,LB]@T
V[4:,extra]=D["B_V"][:,NB]
ans=dict(W_ih=I.reshape(240,8),W_hh=R.reshape(240,80),
         b_ih=bi.reshape(240),b_hh=bh.reshape(240),V=V,c=c)
np.savez("/work/answer.npz",**ans)
print("Saved answer; largest parameter",max(np.max(abs(a)) for a in ans.values()))

# Generate public-law validation inputs, without running any network.
rng=np.random.default_rng(907261)
X=np.zeros((80,256,8))
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49))
            X[i,t:min(t+length,256),ch]=rng.integers(-64,65)/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-amp,amp+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            a=rng.choice([-1,1])*rng.integers(32,65)/64
            b=a*rng.choice([1,-1,0],p=[.5,.25,.25])
            X[i,t:min(t+length,256),6]=a
            X[i,t:min(t+length,256),7]=b
            t+=length
        else:
            t+=1
np.save("/work/validation_inputs.npy",X)
for k in range(16):
    np.save(f"/work/inputs_{k:02d}.npy",X[5*k:5*k+5])
print("Saved 16 batches of five independently generated public-law sequences.")
