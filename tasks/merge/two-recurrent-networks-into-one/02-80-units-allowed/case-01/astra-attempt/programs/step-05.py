# WHY: Construct three analytic merge designs from weights only, plus independent input-law samples for EXECUTE.
import numpy as np
from scipy.linalg import block_diag
from pathlib import Path
D=np.load("/work/sources.npz")
L=np.load("/work/linear_banks.npz")
J=np.load("/work/joint_linear.npz")
ev,E=np.linalg.eigh((J["Q"]+J["Q"].T)/2)
E=E[:,-16:]
EA,EB=E[:48],E[48:]
TBA=EB@np.linalg.pinv(EA)
TAB=EA@np.linalg.pinv(EB)
print("Linear map residuals:",
      np.linalg.norm(TBA@L["A_U"]-L["B_U"]),
      np.linalg.norm(TBA@L["A_d"]-L["B_d"]),
      np.linalg.norm((L["B_M"]@TBA-TBA@L["A_M"])@EA))
print("Maps' operator norms",np.linalg.norm(TBA,2),np.linalg.norm(TAB,2))
def blank():
    return dict(W_ih=np.zeros((240,8)), W_hh=np.zeros((240,80)),
                b_ih=np.zeros(240),b_hh=np.zeros(240),
                V=np.zeros((8,80)),c=np.r_[D["A_c"],D["B_c"]].copy())
def preserve(p,q,T):
    F=blank()
    linp=L[p+"_lin"]; linq=L[q+"_lin"]; nonq=L[q+"_non"]
    P=np.zeros((64,80))
    P[np.ix_(linq,linp)]=T
    P[nonq,64+np.arange(16)]=1
    for g in range(3):
        F["W_ih"][g*80:g*80+64]=D[p+"_W_ih"][g*64:(g+1)*64]
        F["W_hh"][g*80:g*80+64,:64]=D[p+"_W_hh"][g*64:(g+1)*64]
        for name in ["b_ih","b_hh"]:
            F[name][g*80:g*80+64]=D[p+"_"+name][g*64:(g+1)*64]
        rows=g*64+nonq
        dest=g*80+64+np.arange(16)
        F["W_ih"][dest]=D[q+"_W_ih"][rows]
        F["W_hh"][dest]=D[q+"_W_hh"][rows]@P
        F["b_ih"][dest]=D[q+"_b_ih"][rows]
        F["b_hh"][dest]=D[q+"_b_hh"][rows]
    op=0 if p=="A" else 4
    oq=0 if q=="A" else 4
    F["V"][op:op+4,:64]=D[p+"_V"]
    F["V"][oq:oq+4]=D[q+"_V"]@P
    return F
FA=preserve("A","B",TBA)
FB=preserve("B","A",TAB)
np.savez("/work/preserve_A.npz",**FA)
np.savez("/work/preserve_B.npz",**FB)
np.savez("/work/answer.npz",**FA)

F=blank()
s=1e-3
M=E.T@J["M"]@E; U=E.T@J["U"]
F["b_ih"][:16]=50
F["b_ih"][80:96]=-50
F["W_hh"][160:176,:16]=M
F["W_ih"][160:176]=s*U[:,:8]
F["b_ih"][160:176]=s*U[:,8]
for p,Ep,start,outstart in [("A",EA,16,0),("B",EB,32,4)]:
    P=np.zeros((64,80))
    P[L[p+"_lin"],:16]=Ep/s
    non=L[p+"_non"]; dest=start+np.arange(16)
    P[non,dest]=1
    for g in range(3):
        rows=g*64+non
        F["W_ih"][g*80+dest]=D[p+"_W_ih"][rows]
        F["W_hh"][g*80+dest]=D[p+"_W_hh"][rows]@P
        F["b_ih"][g*80+dest]=D[p+"_b_ih"][rows]
        F["b_hh"][g*80+dest]=D[p+"_b_hh"][rows]
    F["V"][outstart:outstart+4]=D[p+"_V"]@P
np.savez("/work/shared_linear.npz",**F)
np.savez("/work/merge_maps.npz",E=E,TBA=TBA,TAB=TAB)

def draw_inputs(n,T,rng):
    X=np.zeros((n,T,8),dtype=np.float64)
    for i in range(n):
        for ch in range(3):
            t=0
            while t<T:
                length=int(rng.integers(8,49))
                X[i,t:min(T,t+length),ch]=rng.integers(-64,65)/64
                t+=length
        for ch in range(3,6):
            a=int(rng.integers(16,65))
            X[i,:,ch]=rng.integers(-a,a+1,size=T)/64
        t=0
        while t<T:
            if rng.random()<1/24:
                length=int(rng.integers(1,4))
                a=int(rng.integers(32,65))*(1 if rng.integers(2) else -1)/64
                m=rng.choice([1,-1,0],p=[.5,.25,.25])
                X[i,t:min(T,t+length),6]=a
                X[i,t:min(T,t+length),7]=m*a
                t+=length
            else:
                t+=1
    return X
rng=np.random.default_rng(160080)
X=draw_inputs(128,256,rng)
np.save("/work/validation_inputs.npy",X)
for k in range(32):
    np.save(f"/work/inputs_{k:02d}.npy",X[k*4:k*4+4])
print("Built preserve_A, preserve_B, shared_linear; answer currently preserve_A.")
print("Each candidate has",sum(x.size for x in F.values()),"parameters.")
