# WHY: Construct activation polyhedra with certified positive second-layer preactivations, then finish ruling out second-layer cancellation pairs.
import sys,numpy as np,pickle
from scipy.optimize import linprog
sys.path.insert(0,"/work")
from region_tools import *
from pair_cert import *
state={k:v.copy() for k,v in np.load("/work/pair_state.npz").items()}
with open("/work/rowmax_certificates.pkl","rb") as f:certs=pickle.load(f)
Z=c["Z"]
def target_cell(target):
    coef=Z[target,:m]; pos=np.flatnonzero(coef>0); neg=np.flatnonzero(coef<0)
    pat=certs[target]["pattern"]; affine=Z[target,m:]+(coef[pos]*pat)@T[pos]
    eps=certs[target]["bound"]/4
    n=12+len(neg)+1
    def solve(signs):
        ids=np.flatnonzero(signs);g=signs[ids,None]*T[ids]
        rows=[];rhs=[]
        # Epigraph for negative-coefficient hinges.
        mat=np.zeros((len(neg),n));mat[:,:12]=T[neg,:12];mat[:,12:-1]=-np.eye(len(neg))
        rows.append(mat);rhs.append(-T[neg,-1])
        mat=np.zeros((1,n));mat[0,:12]=-affine[:12];mat[0,12:-1]=-coef[neg]
        rows.append(mat);rhs.append(np.array([affine[-1]-eps]))
        mat=np.zeros((len(ids),n));mat[:,:12]=-g[:,:12];mat[:,-1]=np.sum(np.abs(g[:,:12]),axis=1)
        rows.append(mat);rhs.append(g[:,-1])
        mat=np.zeros((24,n));mat[:12,:12]=np.eye(12);mat[12:,:12]=-np.eye(12);mat[:,-1]=1
        rows.append(mat);rhs.append(np.r_[w["hi"],-w["lo"]])
        obj=np.zeros(n);obj[-1]=-1
        return linprog(obj,A_ub=np.vstack(rows),b_ub=np.concatenate(rhs),
                       bounds=[(None,None)]*12+[(0,None)]*(len(neg)+1),method="highs")
    prefer=np.where(np.arange(m)%2,1,-1);prefer[pos]=np.where(pat>0,1,-1)
    order=list(pos)+[i for i in range(m) if i not in pos]
    signs=np.zeros(m,dtype=int)
    for k in order:
        signs[k]=prefer[k];r=solve(signs)
        if not r.success or -r.fun<1e-8:
            signs[k]=-prefer[k];r=solve(signs)
            assert r.success and -r.fun>1e-8,(target,k,r)
    return signs,-r.fun,eps
idx=4
dead=np.load("/work/deadrows.npz")["dead"]
while True:
    missing=np.setdiff1d(np.flatnonzero(~state["active2"]),dead)
    if not len(missing):break
    target=int(missing[0])
    signs,margin,eps=target_cell(target)
    act,H,G,P,q=cell_data(signs);L,U=cell_bounds(G,P,q)
    assert U[target]>=eps-1e-6
    cell=dict(signs=signs,margin=margin,act=act,H=H,G=G,P=P,q=q,L=L,U=U,target=target)
    np.savez(f"/work/cell{idx}.npz",**cell)
    used=process_cell(cell,state,idx,maxhinges=0)
    print("cell",idx,"target",target,"margin",margin,"target maximum",U[target],
          "second coverage",state["active2"].sum(),"unresolved second pairs",state["sp"].sum())
    np.savez("/work/pair_state.npz",**state)
    idx+=1
print("remaining second pairs",SP[state["sp"]].tolist())
print("remaining first pairs",FP[state["fp"]].tolist())
print("not positive second rows",np.flatnonzero(~state["active2"]).tolist())
print("all mixed first units rejected",not np.any(state["mixed"]))
np.save("/work/cell_count.npy",idx)
