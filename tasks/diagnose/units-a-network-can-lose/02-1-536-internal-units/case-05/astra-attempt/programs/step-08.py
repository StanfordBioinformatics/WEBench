# WHY: Build a full-dimensional first-layer activation region by LP halfspace splitting, then bound every second-layer affine form on that region.
import numpy as np,time
from scipy.optimize import linprog
D=np.load("/work/weights.npz"); Q=np.load("/work/canonical.npz")
T=Q["T"]; lo,hi=D["lo"],D["hi"]
width=hi-lo
norm=2.**np.ceil(np.log2(np.abs(T[:,:12])@width))
def make_cell(order,force=None):
    rows=[]; rhs=[]; phases=np.zeros(len(T),dtype=int)
    # t measures a common strictly interior margin, including box faces.
    Ab=np.vstack([np.c_[np.eye(12),width],np.c_[-np.eye(12),width]])
    bb=np.r_[hi,-lo]
    last=None
    for g in order:
        opts=[]
        for s in ([force[1]] if force is not None and g==force[0] else [-1,1]):
            row=np.r_[-s*T[g,:12],norm[g]]
            mat=np.vstack([Ab,rows,row]) if rows else np.vstack([Ab,row])
            rr=np.r_[bb,rhs,s*T[g,-1]]
            res=linprog(np.r_[np.zeros(12),-1.],A_ub=mat,b_ub=rr,bounds=[(None,None)]*12+[(0,None)],method="highs")
            if res.success: opts.append((res.x[-1],s,row,res))
        if not opts: raise RuntimeError("No feasible branch")
        margin,s,row,last=max(opts,key=lambda q:q[0])
        if margin<1e-8: raise RuntimeError("Degenerate region")
        phases[g]=s; rows.append(row); rhs.append(s*T[g,-1])
    return phases,float(last.x[-1])
phases,margin=make_cell(np.arange(len(T)))
mask=(Q["sgn"]==phases[Q["gid"]])
R=D["W2"]@(np.c_[D["W1"],D["b1"]]*mask[:,None])
R[:,-1]+=D["b2"]
AA=-phases[:,None]*T[:,:12]; bb=phases*T[:,-1]
mins=[]; maxs=[]
for r in R:
    a=linprog(r[:12],A_ub=AA,b_ub=bb,bounds=list(zip(lo,hi)),method="highs")
    z=linprog(-r[:12],A_ub=AA,b_ub=bb,bounds=list(zip(lo,hi)),method="highs")
    assert a.success and z.success
    mins.append(a.fun+r[-1]); maxs.append(-z.fun+r[-1])
mins,maxs=np.array(mins),np.array(maxs)
print("region margin",margin,"active first units",sum(mask))
print("second-layer positive somewhere",sum(maxs>1e-7),"crossing",sum((mins<0)&(maxs>0)))
cross=np.flatnonzero((mins<-1e-5)&(maxs>1e-5))
print("crossing rows",cross.tolist())
print("crossing bounds",[(int(j),float(mins[j]),float(maxs[j])) for j in cross[:20]])
np.savez("/work/cell0.npz",phases=phases,mask=mask,R=R,mins=mins,maxs=maxs,margin=margin)
# Save the reusable cell construction code, not any network execution.
import inspect
src='''import numpy as np
from scipy.optimize import linprog
D=np.load("/work/weights.npz"); Q=np.load("/work/canonical.npz")
T=Q["T"]; lo,hi=D["lo"],D["hi"]; width=hi-lo
norm=2.**np.ceil(np.log2(np.abs(T[:,:12])@width))
'''
# Source is extracted from this action's saved text only if available; later blocks can define their own helpers.
