# WHY: Build sound LP bounds on a weight-defined activation region for a formal MILP counterexample search.
# This uses affine constraints over a region, never evaluates a network at a selected input.
import numpy as np, time
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack, hstack
from pathlib import Path
s=dict(np.load("/work/algebra.npz"))
align=dict(np.load("/work/alignment.npz"))
R1=s["reps1"]; R2=s["reps2"]; R3=s["reps3"]
n1,n2,n3=map(len,(R1,R2,R3))
gate=46
t0=time.time()

def expr(R, layers):
    parts=[R[:,1:17]]
    for l,n in enumerate(layers):
        parts.append(R[:,17+512*l:17+512*l+n])
    return np.hstack(parts)

E1=expr(R1,[])
E2=expr(R2,[n1])
E3=expr(R3,[n1,n2])
C1,C2,C3=R1[:,0],R2[:,0],R3[:,0]
A0=np.vstack([np.hstack([E1,-np.eye(n1)]),-E2[gate:gate+1]])
b0=np.r_[-C1,C2[gate]]
bounds0=[(-1,1)]*16+[(0,None)]*n1
def extrema(row, A,b,bounds):
    p=linprog(row,A_ub=A,b_ub=b,bounds=bounds,method="highs")
    q=linprog(-row,A_ub=A,b_ub=b,bounds=bounds,method="highs")
    if not p.success or not q.success: raise RuntimeError((p.message,q.message))
    return p.fun,-q.fun

xb=[]
for j in range(16):
    row=np.zeros(16+n1); row[j]=1
    xb.append(extrema(row,A0,b0,bounds0))
lo1=[]; hi1=[]
for row,constant in zip(E1,C1):
    lo,hi=extrema(np.r_[row,np.zeros(n1)],A0,b0,bounds0)
    lo1.append(lo+constant-1e-9)
    hi1.append(hi+constant+1e-9)
lo1=np.array(lo1); hi1=np.array(hi1)
print("Region x bounds:",np.round(xb,4))
print("First-layer signs: off/on/uncertain",
      (hi1<=0).sum(),(lo1>=0).sum(),((lo1<0)&(hi1>0)).sum())

def relaxation(E,C,lo,hi,offset,total):
    rows=[]; rhs=[]
    for i in range(len(C)):
        e=np.zeros(total); e[:E.shape[1]]=E[i]
        h=np.zeros(total); h[offset+i]=1.
        rows.append(e-h); rhs.append(-C[i])
        if hi[i] <=0:
            rows.append(h); rhs.append(0.)
        elif lo[i]>=0:
            rows.append(h-e); rhs.append(C[i])
        else:
            slope=hi[i]/(hi[i]-lo[i])
            rows.append(h-slope*e); rhs.append(slope*(C[i]-lo[i]))
    return np.array(rows),np.array(rhs)

d1=16+n1
A1,b1=relaxation(E1,C1,lo1,hi1,16,d1)
A1=np.vstack([A1,-E2[gate:gate+1]])
b1=np.r_[b1,C2[gate]]
bounds1=[(lo-1e-9,hi+1e-9) for lo,hi in xb]+list(zip(np.maximum(0,lo1),np.maximum(0,hi1)))
lo2=[]; hi2=[]
for row,constant in zip(E2,C2):
    lo,hi=extrema(row,csr_matrix(A1),b1,bounds1)
    lo2.append(lo+constant-1e-9)
    hi2.append(hi+constant+1e-9)
lo2=np.array(lo2); hi2=np.array(hi2)
lo2[gate]=0.
print("Second-layer signs: off/on/uncertain",
      (hi2<=0).sum(),(lo2>=0).sum(),((lo2<0)&(hi2>0)).sum())

d2=d1+n2
A2,b2=relaxation(E2,C2,lo2,hi2,d1,d2)
A2=np.vstack([np.pad(A1,((0,0),(0,n2))),A2])
b2=np.r_[b1,b2]
extra=[]; rhs=[]
for bg,ag in align["map2"]:
    if bg==ag: continue
    hd=np.zeros(d2); hd[d1+ag]=1.; hd[d1+bg]=-1.
    delta=np.r_[E2[ag]-E2[bg],np.zeros(n2)]
    dc=C2[ag]-C2[bg]
    extra.extend([-hd,hd-delta]); rhs.extend([0.,dc])
A2=np.vstack([A2,extra]); b2=np.r_[b2,rhs]
bounds2=bounds1+list(zip(np.maximum(0,lo2),np.maximum(0,hi2)))
A2=csr_matrix(A2)
dmax=np.zeros(n2)
for bg,ag in align["map2"]:
    if bg==ag: continue
    row=np.zeros(d2); row[d1+ag]=-1.; row[d1+bg]=1.
    rr=linprog(row,A_ub=A2,b_ub=b2,bounds=bounds2,method="highs")
    if not rr.success: raise RuntimeError(rr.message)
    dmax[ag]=max(0.,-rr.fun+1e-9)
print("Second-layer difference bound range",dmax.min(),dmax.max())

# Bound A third-layer expressions by LP, and B using the paired pre-activation difference.
lo3=np.zeros(n3); hi3=np.zeros(n3)
delta3lo=np.zeros(n3); delta3hi=np.zeros(n3)
for bg,ag in align["map3"]:
    lo,hi=extrema(E3[ag],A2,b2,bounds2)
    lo3[ag]=lo+C3[ag]-1e-8
    hi3[ag]=hi+C3[ag]+1e-8
    co=E3[ag,d1:d2]
    dl=np.minimum(co,0)@dmax
    du=np.maximum(co,0)@dmax
    delta3lo[ag]=dl; delta3hi[ag]=du
    lo3[bg]=lo3[ag]-du-1e-8
    hi3[bg]=hi3[ag]-dl+1e-8
print("Third-layer signs: off/on/uncertain",
      (hi3<=0).sum(),(lo3>=0).sum(),((lo3<0)&(hi3>0)).sum())
print("Third-layer bound ranges",lo3.min(),hi3.max())
np.savez("/work/mip_bounds.npz",gate=np.array(gate),xb=np.array(xb),
         E1=E1,C1=C1,lo1=lo1,hi1=hi1,E2=E2,C2=C2,lo2=lo2,hi2=hi2,
         E3=E3,C3=C3,lo3=lo3,hi3=hi3,dmax=dmax,
         delta3lo=delta3lo,delta3hi=delta3hi)
print("Bound construction seconds:",time.time()-t0)
