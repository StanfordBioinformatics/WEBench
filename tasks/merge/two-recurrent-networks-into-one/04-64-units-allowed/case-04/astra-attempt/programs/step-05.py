# WHY: Construct GRUs by projecting weight-derived linear auxiliary dynamics, retaining both nonlinear cores unchanged.
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
D=np.load("/work/sources.npz")
S={p:dict(np.load("/work/structure_"+p+".npz")) for p in ("A","B")}
M=block_diag(S["A"]["M"],S["B"]["M"])
U=np.vstack([S[p]["U"] for p in ("A","B")])
d=np.concatenate([S[p]["d"] for p in ("A","B")])
G=np.column_stack([U,d])
P=solve_discrete_lyapunov(M,G@G.T)
ev,Q=np.linalg.eigh((P+P.T)/2)
Q=Q[:,::-1]; ev=ev[::-1]
print("joint controllability sqrt eig",np.sqrt(np.maximum(ev,0)))
for k in (15,30):
    q=Q[:,:k]
    print("joint rank",k,"invariance residual",np.linalg.norm(M@q-q@(q.T@M@q)),
          "drive residual",np.linalg.norm(G-q@(q.T@G)))
Qs=[]
for p in ("A","B"):
    m=S[p]["M"]; g=np.column_stack([S[p]["U"],S[p]["d"]])
    pp=solve_discrete_lyapunov(m,g@g.T)
    e,q=np.linalg.eigh((pp+pp.T)/2)
    Qs.append(q[:,-15:][:,::-1])
separate=block_diag(*Qs)
def construct(q,path):
    H=64; k=q.shape[1]; nc=sum(len(S[p]["core"]) for p in ("A","B"))
    assert nc+k<=64
    scale=0.01
    wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H))
    bi=np.zeros((3,H)); bh=np.zeros((3,H)); v=np.zeros((8,H))
    lc=np.arange(nc,nc+k)
    wi[2,lc]=scale*(q.T@U)
    wh[2][np.ix_(lc,lc)]=q.T@M@q
    bi[2,lc]=scale*(q.T@d)
    bi[0,lc]=40; bi[1,lc]=-40
    co=0; ao=0
    for j,p in enumerate(("A","B")):
        core=S[p]["core"]; aux=S[p]["aux"]; cc=np.arange(co,co+len(core))
        qp=q[ao:ao+len(aux)]
        ir=D[p+"_W_ih"].reshape(3,64,8); rr=D[p+"_W_hh"].reshape(3,64,64)
        ib=D[p+"_b_ih"].reshape(3,64); hb=D[p+"_b_hh"].reshape(3,64)
        for g in range(3):
            wi[g,cc]=ir[g,core]
            bi[g,cc]=ib[g,core]; bh[g,cc]=hb[g,core]
            wh[g][np.ix_(cc,cc)]=rr[g][np.ix_(core,core)]
            wh[g][np.ix_(cc,lc)]=rr[g][np.ix_(core,aux)]@qp/scale
        v[4*j:4*j+4,cc]=D[p+"_V"][:,core]
        v[4*j:4*j+4,lc]=D[p+"_V"][:,aux]@qp/scale
        co+=len(core); ao+=len(aux)
    np.savez(path,W_ih=wi.reshape(192,8),W_hh=wh.reshape(192,64),
             b_ih=bi.reshape(192),b_hh=bh.reshape(192),V=v,c=np.concatenate([D["A_c"],D["B_c"]]))
    print(path,"units",nc+k,"max weight",max(np.max(np.abs(a)) for a in (wi,wh,bi,bh,v)))
construct(separate,"/work/separate_linear.npz")
construct(Q[:,:15],"/work/shared_linear.npz")
np.savez("/work/linear_reduction.npz",M=M,U=U,d=d,Q=Q[:,:15],separate=separate)
