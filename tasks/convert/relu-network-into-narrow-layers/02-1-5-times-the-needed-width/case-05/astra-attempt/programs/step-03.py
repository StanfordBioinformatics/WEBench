# WHY: Construct the target by exact weight identities, rank factorization,
# and box bounds; no network is evaluated on any input.
import numpy as np
import sympy as sp

D=np.load("/work/source_arrays.npz")
R1=np.load("/work/reduction1.npz")
F,H,hc,M2,d2=[R1[k] for k in ["F","H","hc","M2","d2"]]
lo,hi=D["box_lo"],D["box_hi"]
W3,b3,Vs,cs=[D[k] for k in ["src_W3","src_b3","src_V","src_c"]]
def S(a):
    a=np.asarray(a)
    if a.ndim==1: a=a[:,None]
    return sp.Matrix([[sp.Rational(float(v)) for v in row] for row in a])
def N(a): return np.array(a,dtype=np.float64)
def vec(a): return N(a).ravel()

def proportional_groups(M,d):
    keys={}; reps=[]; group=[]; factors=[]
    for i in range(M.rows):
        row=list(M.row(i))+[d[i]]
        pivot=next(v for v in row if v!=0)
        key=tuple(v/pivot for v in row)
        if key not in keys:
            keys[key]=len(reps); reps.append(i)
        j=keys[key]; r=reps[j]
        rr=list(M.row(r))+[d[r]]
        k=next(k for k,v in enumerate(rr) if v!=0)
        group.append(j); factors.append(row[k]/rr[k])
    return reps,group,factors

# Shift input carries to a strictly positive range.
shift=1-lo
qshift=np.r_[np.zeros(7),shift]
M=S(M2); d=S(d2)-M*S(qshift)
pivrows=list(M.T.rref()[1])
P=M[pivrows,:]
pivcols=list(P.rref()[1])
R=M[:,pivcols]*P[:,pivcols].inv()
assert M==R*P

flo=np.minimum(F[:,:5]*lo,F[:,:5]*hi).sum(1)+F[:,5]
fhi=np.maximum(F[:,:5]*lo,F[:,:5]*hi).sum(1)+F[:,5]
qlo=np.r_[np.zeros(7),lo+shift]
qhi=np.r_[np.maximum(abs(flo),abs(fhi)),hi+shift]
def affine_bounds(A,b,l,u):
    return (np.minimum(A*l,A*u).sum(1)+b,
            np.maximum(A*l,A*u).sum(1)+b)

reps2,groups2,factors2=proportional_groups(M,d)
assert len(reps2)==9 and len(pivrows)==8
B2=M[reps2,:]; eB2=d[reps2,:]
pl,pu=affine_bounds(N(P),np.zeros(P.rows),qlo,qhi)
t=np.ceil(1-pl)
assert np.all(pl+t>=1)
J=sp.zeros(14,len(reps2))
for i,(j,f) in enumerate(zip(groups2,factors2)): J[i,j]=abs(f)/2
H2=J.row_join(R/2)
hc2=(d-R*S(t))/2
# Symbolic coefficient checks for ReLU = (abs + identity)/2.
assert 2*H2[:,len(reps2):]*P==M
assert 2*hc2+R*S(t)==d

M3=S(W3)*H2
d3=S(W3)*hc2+S(b3)
reps3,groups3,factors3=proportional_groups(M3,d3)
assert len(reps3)==7
B3=M3[reps3,:]; eB3=d3[reps3,:]
T=sp.zeros(4,len(reps3))
for i,(j,f) in enumerate(zip(groups3,factors3)):
    T[:,j] += S(Vs)[:,i]*abs(f)/2
U=S(Vs)*M3/2
v=S(Vs)*d3/2+S(cs)

bl,bu=affine_bounds(N(B2),vec(eB2),qlo,qhi)
u4lo=np.r_[np.zeros(len(reps2)),pl+t]
u4hi=np.r_[np.maximum(abs(bl),abs(bu)),pu+t]
ul,uu=affine_bounds(N(U),np.zeros(4),u4lo,u4hi)
head_shift=np.ceil(1-ul)
assert np.all(ul+head_shift>=1)

# Scales: all inverses appearing in weights remain below the magnitude limit.
eps=2.0**-60
alpha=2.0**-16
delta=2.0**-44
lam=alpha*delta
beta=2.0**-20

A1=np.zeros((8,5)); A1[:5]=eps*np.eye(5); b1=np.zeros(8)
A2=np.zeros((14,8)); b2=np.zeros(14)
A2[:7,:5]=(alpha/eps)*F[:,:5]; b2[:7]=alpha*F[:,5]
A2[7:12,:5]=(alpha/eps)*np.eye(5); b2[7:12]=alpha*shift
A3=np.zeros((12,14)); A3[:,:12]=delta*np.eye(12); b3t=np.zeros(12)
A4=(beta/lam)*N(B2.col_join(P))
b4=beta*np.r_[vec(eB2),t]
A5=(1/beta)*N(B3.col_join(U))
b5=np.r_[vec(eB3),head_shift]
V=N(T.row_join(sp.eye(4)))
c=vec(v)-head_shift

answer=dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3t,
            A4=A4,b4=b4,A5=A5,b5=b5,V=V,c=c)
for k,a in answer.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.max(abs(a))<=1e15
np.savez("/work/answer.npz",**answer)
np.savez("/work/design.npz",F=F,shift=shift,qlo=qlo,qhi=qhi,
         M2=N(M),d2=vec(d),P=N(P),R=N(R),t=t,
         reps2=reps2,groups2=groups2,factors2=np.array(factors2,dtype=float),
         B2=N(B2),eB2=vec(eB2),H2=N(H2),hc2=vec(hc2),
         M3=N(M3),d3=vec(d3),reps3=reps3,groups3=groups3,
         factors3=np.array(factors3,dtype=float),T=N(T),U=N(U),v=vec(v),
         u4lo=u4lo,u4hi=u4hi,head_shift=head_shift,
         scales=np.array([eps,alpha,delta,lam,beta]))
print("Second-layer representatives:",reps2)
print("Second-layer row basis:",pivrows)
print("Exact reconstruction R:\n",N(R))
print("Third-layer representatives:",reps3)
print("Third-layer factors:",factors3)
print("Bounds on triangle preactivations:",alpha*np.r_[flo,lo+shift],
      alpha*np.r_[fhi,hi+shift])
print("Softsign input upper bound:",lam*qhi)
print("Positive second-layer carries, lower bound:",pl+t)
print("Positive final carries, lower bound:",ul+head_shift)
print("Target maximum weight magnitudes:")
for k,a in answer.items(): print(k,a.shape,float(np.max(abs(a))))
print("Wrote /work/answer.npz")
