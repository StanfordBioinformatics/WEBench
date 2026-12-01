# WHY: Correct the symbolic partition and compute sound bounds for the reduced activation-region MILP.
from pathlib import Path
code=r'''
import numpy as np, time
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
s=dict(np.load("/work/algebra.npz")); al=dict(np.load("/work/alignment.npz"))
lp=dict(np.load("/work/gate_lps.npz"))
R1,R2,R3=[s[f"reps{l}"] for l in (1,2,3)]
n1,n2,n3=map(len,(R1,R2,R3)); d1=16+n1
E1=R1[:,1:17];C1=R1[:,0]
E2=np.hstack([R2[:,1:17],R2[:,17:17+n1]]);C2=R2[:,0]
maxima=dict(zip(lp["groups"].astype(int),lp["maxima"]))
dead=[g for g in range(n2) if g in maxima and maxima[g]<0]
mixed=[g for g in range(n2) if np.any(R2[g,17:17+n1]>0)]
active=[g for g in range(n2) if g not in dead and g not in mixed]
regiongroups=[int(bg) for bg,ag in al["map2"] if int(bg) in active]
print("Second-layer active/dead/mixed",len(active),len(dead),len(mixed),flush=True)
assert set(active+dead+mixed)==set(range(n2))
d=d1+len(mixed)
sub=np.zeros((n2,d)); subc=np.zeros(n2)
for g in active:
    sub[g,:d1]=E2[g];subc[g]=C2[g]
for j,g in enumerate(mixed):sub[g,d1+j]=1.
E3base=np.hstack([R3[:,1:17],R3[:,17:17+n1],np.zeros((n3,len(mixed)))])
co3=R3[:,529:529+n2]
T3=E3base+co3@sub; Tc3=R3[:,0]+co3@subc
diff=s["A_output"]-s["B_output"]
direct=np.r_[diff[1:17],diff[17:17+n1],np.zeros(len(mixed))]
direct+=diff[529:529+n2]@sub
directc=diff[0]+diff[529:529+n2]@subc
pairs=np.array([(int(bg),int(ag)) for bg,ag in al["map3"] if s["A_output"][1041+ag]!=0])
coef=np.array([s["A_output"][1041+ag] for bg,ag in pairs])
A0=np.vstack([np.hstack([E1,-np.eye(n1)]),-E2[regiongroups]])
b0=np.r_[-C1,C2[regiongroups]]
bounds0=[(-1,1)]*16+[(0,None)]*n1
def extrema(row,A,b,bounds):
    a=linprog(row,A_ub=A,b_ub=b,bounds=bounds,method="highs")
    z=linprog(-row,A_ub=A,b_ub=b,bounds=bounds,method="highs")
    if not a.success or not z.success:raise RuntimeError((a.message,z.message))
    return a.fun,-z.fun
t0=time.time()
xb=np.array([extrema(np.eye(d1)[j],A0,b0,bounds0) for j in range(16)])
lo1=[];hi1=[]
for e,c in zip(E1,C1):
    lo,hi=extrema(np.r_[e,np.zeros(n1)],A0,b0,bounds0)
    lo1.append(lo+c-1e-9);hi1.append(hi+c+1e-9)
lo1=np.array(lo1);hi1=np.array(hi1)
def relaxation(E,C,lo,hi,offset,total):
    rows=[];rhs=[]
    for i in range(len(C)):
        e=np.zeros(total);e[:E.shape[1]]=E[i]
        h=np.zeros(total);h[offset+i]=1.
        rows.append(e-h);rhs.append(-C[i])
        if hi[i]<=0:rows.append(h);rhs.append(0.)
        elif lo[i]>=0:rows.append(h-e);rhs.append(C[i])
        else:
            a=hi[i]/(hi[i]-lo[i])
            rows.append(h-a*e);rhs.append(a*(C[i]-lo[i]))
    return np.array(rows),np.array(rhs)
A1,b1=relaxation(E1,C1,lo1,hi1,16,d1)
A1=np.vstack([A1,-E2[regiongroups]])
b1=np.r_[b1,C2[regiongroups]]
bounds1=[(max(-1.,lo-1e-9),min(1.,hi+1e-9)) for lo,hi in xb]
bounds1+=list(zip(np.maximum(0,lo1),np.maximum(0,hi1)))
A1=csr_matrix(A1)
EM=E2[mixed]; CM=C2[mixed]
loM=[];hiM=[]
for e,c in zip(EM,CM):
    lo,hi=extrema(e,A1,b1,bounds1)
    loM.append(lo+c-1e-8);hiM.append(hi+c+1e-8)
loM=np.array(loM);hiM=np.array(hiM)
AM,bM=relaxation(EM,CM,loM,hiM,d1,d)
AM=csr_matrix(np.vstack([np.pad(A1.toarray(),((0,0),(0,len(mixed)))),AM]))
bM=np.r_[b1,bM]
boundsM=bounds1+list(zip(np.maximum(0,loM),np.maximum(0,hiM)))
lo3=np.zeros(n3);hi3=np.zeros(n3)
dlo=[];dhi=[]
for bg,ag in pairs:
    de=T3[ag]-T3[bg];dc=Tc3[ag]-Tc3[bg]
    dl,du=extrema(de,AM,bM,boundsM)
    dl+=dc-1e-8;du+=dc+1e-8
    dlo.append(dl);dhi.append(du)
    lo,hi=extrema(T3[ag],AM,bM,boundsM)
    lo3[ag]=lo+Tc3[ag]-1e-8;hi3[ag]=hi+Tc3[ag]+1e-8
    lo3[bg]=lo3[ag]-du-1e-8;hi3[bg]=hi3[ag]-dl+1e-8
print("Bound time",time.time()-t0)
print("Uncertain first/mixed gates",((lo1<0)&(hi1>0)).sum(),((loM<0)&(hiM>0)).sum())
print("Third difference bound extrema",np.min(dlo),np.max(dhi))
np.savez("/work/common_bounds.npz",E1=E1,C1=C1,lo1=lo1,hi1=hi1,
         EM=EM,CM=CM,loM=loM,hiM=hiM,T3=T3,Tc3=Tc3,lo3=lo3,hi3=hi3,
         dlo=np.array(dlo),dhi=np.array(dhi),pairs=pairs,coef=coef,
         direct=direct,directc=np.array(directc),regionE=E2[regiongroups],
         regionC=C2[regiongroups],xb=xb)
'''
Path("/work/common_bounds.py").write_text(code)
exec(code)
