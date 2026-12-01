# WHY: Save reusable LP-region and finite-field certificates, and exhaustively track which singleton/pair removals remain algebraically possible.
import numpy as np
code = r'''
import numpy as np
from scipy.optimize import linprog
D=np.load("/work/weights.npz"); Q=np.load("/work/canonical.npz")
T=Q["T"]; lo,hi=D["lo"],D["hi"]; width=hi-lo
A=np.c_[D["W1"],D["b1"]]; C=D["W2"]; v=D["W3"].ravel()
norm=2.**np.ceil(np.log2(np.abs(T[:,:12])@width))
prime=65521
def make_cell(order,force=None):
    rows=[]; rhs=[]; phases=np.zeros(len(T),dtype=int)
    Ab=np.vstack([np.c_[np.eye(12),width],np.c_[-np.eye(12),width]])
    bb=np.r_[hi,-lo]
    for g in order:
        opts=[]
        choices=[force[1]] if force is not None and g==force[0] else [-1,1]
        for s in choices:
            row=np.r_[-s*T[g,:12],norm[g]]
            mat=np.vstack([Ab,rows,row]) if rows else np.vstack([Ab,row])
            res=linprog(np.r_[np.zeros(12),-1.],A_ub=mat,b_ub=np.r_[bb,rhs,s*T[g,-1]],
                        bounds=[(None,None)]*12+[(0,None)],method="highs")
            if res.success: opts.append((res.x[-1],s,row))
        if not opts: raise RuntimeError("No feasible phase")
        margin,s,row=max(opts,key=lambda q:q[0])
        if margin<1e-8: raise RuntimeError("Degenerate region")
        phases[g]=s; rows.append(row); rhs.append(s*T[g,-1])
    mask=Q["sgn"]==phases[Q["gid"]]
    R=C@(A*mask[:,None]); R[:,-1]+=D["b2"]
    return dict(phases=phases,mask=mask,R=R,margin=margin)
def affine_bounds(cell,rows,both=False):
    phases=cell["phases"]; R=cell["R"]
    AA=-phases[:,None]*T[:,:12]; bb=phases*T[:,-1]
    mins=np.full(768,np.nan); maxs=np.full(768,np.nan)
    for j in rows:
        r=R[j]
        z=linprog(-r[:12],A_ub=AA,b_ub=bb,bounds=list(zip(lo,hi)),method="highs")
        assert z.success
        maxs[j]=-z.fun+r[-1]
        if both:
            z=linprog(r[:12],A_ub=AA,b_ub=bb,bounds=list(zip(lo,hi)),method="highs")
            assert z.success
            mins[j]=z.fun+r[-1]
    return mins,maxs
def rankmod(M):
    p=prime; M=M.copy()%p; r=0
    for c in range(M.shape[1]):
        ids=np.flatnonzero(M[r:,c])
        if not len(ids): continue
        t=r+ids[0]; M[[r,t]]=M[[t,r]]
        M[r]=M[r]*pow(int(M[r,c]),-1,p)%p
        for k in range(r+1,len(M)):
            if M[k,c]: M[k]=(M[k]-M[k,c]*M[r])%p
        r+=1
        if r==len(M): break
    return r
def kink_certificate(cell,j):
    p=prime; R=cell["R"]; mask=cell["mask"]
    shift=A*(C[j]*mask)[:,None]
    den=1
    while np.any(R*den!=np.rint(R*den)) or np.any(shift*den!=np.rint(shift*den)): den*=2
    RI=np.rint(R*den).astype(np.int64); SI=np.rint(shift*den).astype(np.int64)
    anchor=RI[j]%p
    pivot=int(np.flatnonzero(anchor)[0])
    keep=np.array([k for k in range(13) if k!=pivot])
    tail=anchor[keep]*pow(int(anchor[pivot]),-1,p)%p
    def project(M):
        M=M.astype(np.int64)%p
        return (M[:,keep]-M[:,pivot,None]*tail)%p
    B=project(RI); V=project(T); shifts=project(SI)
    same=np.flatnonzero(np.all(B==0,axis=1))
    if not np.array_equal(same,[j]): return None,("nonunique anchor",same.tolist())
    g,h=np.triu_indices(len(T),1)
    X,Y=V[g],V[h]
    cross=np.c_[X[:,1]*Y[:,2]-X[:,2]*Y[:,1],
                X[:,2]*Y[:,0]-X[:,0]*Y[:,2],
                X[:,0]*Y[:,1]-X[:,1]*Y[:,0]]%p
    badcross=np.flatnonzero(np.all(cross==0,axis=1))
    for k in badcross:
        if rankmod(np.stack([V[g[k]],V[h[k]]]))<2:
            return None,("dependent forms",int(g[k]),int(h[k]))
    rowidx=np.flatnonzero(np.any(B!=0,axis=1))
    exceptions=[]
    for start in range(0,len(g),2048):
        end=min(start+2048,len(g))
        z=(B[rowidx,:3]@cross[start:end].T)%p
        rr,cc=np.where(z==0)
        for r,k in zip(rowidx[rr],cc+start):
            if rankmod(np.stack([B[r],V[g[k]],V[h[k]]]))<3:
                exceptions.append((int(r),int(g[k]),int(h[k])))
    if exceptions: return None,("rank exceptions",exceptions[:20])
    return shifts,("certified",j,den,p)
def update_first(possible,mixed,shifts):
    # Zero projected shift is necessary for a silent singleton/pair.
    keys={}
    for i,row in enumerate(shifts): keys.setdefault(tuple(row),[]).append(i)
    allowed=np.zeros((768,768),dtype=bool)
    for i,row in enumerate(shifts):
        for k in keys.get(tuple((-row)%prime),[]): allowed[i,k]=True
    possible &= allowed
    mixed &= np.all(shifts==0,axis=1)
def update_second(possible,positive,cell,maxs):
    pos=maxs>1e-6
    R=cell["R"]*v[:,None]
    keys={}
    for j,r in enumerate(R): keys.setdefault(tuple(r),[]).append(j)
    allow=np.zeros((768,768),dtype=bool)
    for j,r in enumerate(R):
        for k in keys.get(tuple(-r),[]): allow[j,k]=True
    possible &= (~(pos[:,None]|pos[None,:]))|allow
    positive |= pos
'''
open("/work/region_helpers.py","w").write(code)
exec(code)
cell=dict(np.load("/work/cell0.npz"))
first=np.ones((768,768),dtype=bool); mixed=np.ones(768,dtype=bool)
second=np.ones((768,768),dtype=bool); positive=np.zeros(768,dtype=bool)
update_second(second,positive,cell,cell["maxs"])
for j in [2,4]:
    shifts,info=kink_certificate(cell,j)
    print("cell0",info)
    assert shifts is not None
    update_first(first,mixed,shifts)
np.savez("/work/progress.npz",first=first,mixed=mixed,second=second,positive=positive,ncells=1)
print("remaining first singleton candidates",np.flatnonzero(np.diag(first)).tolist())
print("remaining first pairs",np.count_nonzero(np.triu(first,1)),"mixed first locations",sum(mixed))
print("second positive",sum(positive),"remaining second pairs",np.count_nonzero(np.triu(second,1)))
