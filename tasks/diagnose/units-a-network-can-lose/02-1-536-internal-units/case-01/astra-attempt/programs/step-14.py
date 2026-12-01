# WHY: Find certified positive activation cells for remaining second-layer units using MILP followed by convex superlevel-set LPs.
from pathlib import Path
Path("/work/positive_region.py").write_text(r'''
import numpy as np,time
from scipy.optimize import milp,linprog,Bounds,LinearConstraint
from scipy.sparse import csr_matrix,hstack,vstack,eye
def positive_region(w,c,j,seed=0,threshold=1.0,limit=90):
    R,A,D,L,U=[c[k] for k in ["R","A","D","L","U"]]
    n=len(R);pos=np.flatnonzero(A[j]>0);neg=np.flatnonzero(A[j]<0);np_=len(pos)
    # Only positive-coefficient hinges require binary graph constraints.
    M1=hstack([csr_matrix(R[:,:12]),-eye(n),csr_matrix((n,np_))],format="csr")
    E=csr_matrix((np.ones(np_),(np.arange(np_),pos)),shape=(np_,n))
    M2=hstack([csr_matrix((np_,12)),E,-csr_matrix(np.diag(U[pos]))],format="csr")
    M3=hstack([-csr_matrix(R[pos,:12]),E,-csr_matrix(np.diag(L[pos]))],format="csr")
    M4=csr_matrix(-np.r_[D[j,:12],A[j],np.zeros(np_)][None,:])
    M=vstack([M1,M2,M3,M4],format="csr")
    rhs=np.r_[-R[:,-1],np.zeros(np_),R[pos,-1]-L[pos],D[j,-1]-threshold]
    start=time.time()
    res=milp(np.zeros(12+n+np_),integrality=np.r_[np.zeros(12+n),np.ones(np_)],
             bounds=Bounds(np.r_[w["lo"],np.zeros(n+np_)],np.r_[w["hi"],U,np.ones(np_)]),
             constraints=LinearConstraint(M,np.full(len(rhs),-np.inf),rhs),
             options={"time_limit":limit})
    print("positive MILP",j,"status",res.status,"seconds",round(time.time()-start,2),flush=True)
    if res.x is None:return None
    bits=np.rint(res.x[12+n:]).astype(int);sel=pos[bits==1]
    aff=D[j]+A[j,sel]@R[sel]
    # Convex superlevel description after fixing positive-hinge branches.
    # Variables x, negative-coefficient epigraph variables, and interior margin t.
    nn=len(neg);nv=12+nn+1
    C=[];rhs=[]
    for k,g in enumerate(neg):
        row=np.zeros(nv);row[:12]=R[g,:12];row[12+k]=-1
        C.append(row);rhs.append(-R[g,-1])
    row=np.r_[-aff[:12],-A[j,neg],0]
    C.append(row);rhs.append(aff[-1]-threshold)
    span=w["hi"]-w["lo"]
    for k in range(12):
        row=np.zeros(nv);row[k]=1;row[-1]=span[k]
        C.append(row);rhs.append(w["hi"][k])
        row=np.zeros(nv);row[k]=-1;row[-1]=span[k]
        C.append(row);rhs.append(-w["lo"][k])
    branch=np.full(n,-1,dtype=int);branch[pos]=bits
    width=U-L
    def constraint(g,b):
        s=2*b-1;row=np.zeros(nv);row[:12]=-s*R[g,:12];row[-1]=width[g]
        return row,s*R[g,-1]
    for g,b in zip(pos,bits):
        row,r=constraint(g,b);C.append(row);rhs.append(r)
    bounds=[(None,None)]*12+[(0,float(U[g])) for g in neg]+[(0,.5)]
    obj=np.r_[np.zeros(nv-1),-1.]
    rng=np.random.default_rng(seed)
    for g in rng.permutation(n):
        if branch[g]>=0:continue
        prefer=int(rng.integers(2))
        for b in [prefer,1-prefer]:
            row,r=constraint(g,b)
            out=linprog(obj,A_ub=np.array(C+[row]),b_ub=np.array(rhs+[r]),
                        bounds=bounds,method="highs")
            if out.success and -out.fun>1e-8:
                branch[g]=b;C.append(row);rhs.append(r);break
        assert branch[g]>=0,(j,g)
    T=D+(A*branch[None,:])@R
    print("positive cell",j,"margin",float(-out.fun),flush=True)
    return dict(branch=branch,T=T,target=j)
def analyze_second(w,c,region,state):
    branch,T=[region[k] for k in ["branch","T"]]
    signs=2*branch-1;R=c["R"]
    M=-signs[:,None]*R[:,:12];rhs=signs*R[:,-1]
    pending=np.where(~state["positive"])[0]
    H=w["W3"].ravel()[:,None]*T
    for j in pending:
        res=linprog(-T[j,:12],A_ub=M,b_ub=rhs,
                    bounds=list(zip(w["lo"],w["hi"])),method="highs")
        assert res.success
        upper=-res.fun+T[j,-1]
        if upper>1e-7:
            state["positive"][j]=True
            same=np.all(H==-H[j],axis=1)
            state["sp"][j,:]&=same
            state["sp"][:,j]&=same
            print("new positive",int(j),"cell maximum",upper,flush=True)
    print("second pairs remaining",int(state["sp"].sum()),flush=True)
    return state
''')
import sys,numpy as np,time
sys.path.insert(0,"/work")
from positive_region import positive_region,analyze_second
w=np.load("/work/source_weights.npz");c=np.load("/work/canonical.npz")
state=dict(np.load("/work/candidate_state.npz"))
for j in [36,344,385,496,673,694,767]:
    if state["positive"][j]:continue
    reg=positive_region(w,c,j,seed=j,limit=90)
    if reg is None:continue
    np.savez(f"/work/region_positive_{j}.npz",**reg)
    state=analyze_second(w,c,reg,state)
    np.savez("/work/candidate_state.npz",**state)
print("remaining pairs",np.argwhere(state["sp"]).tolist())
print("never positive",np.where(~state["positive"])[0].tolist())
