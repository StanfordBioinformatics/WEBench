# WHY: Refine bottleneck representatives using only a declared tensor-space objective.
import sys,numpy as np
sys.path.insert(0,"/work")
from weight_compression import conic_projection
D=np.load("/work/source_weights.npz")
old=np.load("/work/centered_blocks.npz")
B={k:old[k].copy() for k in old.files}
F=np.load("/work/aligned_heads.npz")
L=np.linalg.cholesky(B["last_metric"]+1e-10*np.eye(48))
A=np.c_[B["all_c4_w"]@L,.5*B["all_c4_center"]]
H2=F["F2"][:,:96]+2*F["F2"][:,96:]
H1=F["F1"][:,:96]+2*F["F1"][:,96:]
H=np.r_[H2,H1]
H/=np.maximum(np.linalg.norm(H,axis=1,keepdims=True),1e-12)
target=H@A
norm=np.maximum(np.linalg.norm(A,axis=1),1e-12)
G=A@A.T
cos=np.maximum(G/np.outer(norm,norm),0)**2
importance=np.linalg.norm(H,axis=0)**2*norm**2
importance/=importance.sum()
target_norm=np.sum(target*target)

def objective(sel):
    a=A[sel]
    lam=.05*np.median(np.sum(a*a,axis=1))
    readout=np.linalg.solve(a@a.T+lam*np.eye(16),(target@a.T).T).T
    residual=np.sum((target-readout@a)**2)/target_norm
    coverage=np.sum(importance*(1-cos[:,sel].max(1)))
    return .3*coverage+.7*residual,coverage,residual

sel=list(B["sel4"].astype(int))
print("initial objective/coverage/class-product",objective(sel))
for it in range(10):
    base=objective(sel)[0];best=(base,None)
    unused=[i for i in range(96) if i not in sel]
    for j in range(16):
        for i in unused:
            trial=sel.copy();trial[j]=i
            value=objective(trial)[0]
            if value<best[0]-1e-8:best=(value,trial)
    if best[1] is None:break
    sel=best[1]
    print("swap",it+1,objective(sel))
P=conic_projection(A,sel,max_terms=3)
B["sel4"]=np.array(sel)
B["P4"]=P
B["c4_w"]=B["all_c4_w"][sel,:,None,None]
B["c4_center"]=B["all_c4_center"][sel]
B["c4_b"]=B["c4_center"]-B["c4_w"][:,:,0,0]@B["direction3"]
a=A[sel]
lam=.2*np.median(np.sum(a*a,axis=1))
T=np.linalg.solve(a@a.T+lam*np.eye(16),(A@a.T+lam*P).T).T
print("final selected",sel)
print("conic relative row error",np.linalg.norm(A-P@a)/np.linalg.norm(A))
print("regularized class-product residual",np.linalg.norm(H@A-H@T@a)/np.linalg.norm(H@A))
B["head_transport"]=T
np.savez("/work/final_blocks.npz",**B)
