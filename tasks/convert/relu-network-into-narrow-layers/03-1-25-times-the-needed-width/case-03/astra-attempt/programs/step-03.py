# WHY: Derive the remaining conversion using exact weight algebra and whole-box interval bounds.
import numpy as np, sympy as sp
D=np.load("/work/source_copy.npz"); E=np.load("/work/algebra1.npz")
def sm(a): return sp.Matrix(np.asarray(a).tolist()).applyfunc(sp.Rational)
def arr(a): return np.array(a,dtype=np.float64)
def interval(M,l,u,b=None):
    low=np.maximum(M,0)@l+np.minimum(M,0)@u
    high=np.maximum(M,0)@u+np.minimum(M,0)@l
    if b is not None: low+=b; high+=b
    return low,high
Q=E["Q"]; B=E["B2"]; d=E["d2"]; m=len(Q)
ql,qu=interval(Q[:,:5],D["box_lo"],D["box_hi"],Q[:,5])
fl=np.r_[np.zeros(m),D["box_lo"]]
fu=np.r_[np.maximum(abs(ql),abs(qu)),D["box_hi"]]
p2l,p2u=interval(B,fl,fu,d)
print("second-layer certified interval bounds:\n",np.c_[p2l,p2u])
inds=list(sm(B.T).rref()[1]); C=B[inds]; dc=d[inds]
cols=list(sm(C).rref()[1])
Rs=sm(B[:,cols])*sm(C[:,cols]).inv()
assert Rs*sm(C)==sm(B)
R=arr(Rs); off=d-R@dc
tl,tu=p2l[inds],p2u[inds]
forms=[]; mapping={}; stable=[]
for i in range(len(d)):
    if p2l[i]>=0:
        stable.append((i,"positive"))
    elif p2u[i]<=0:
        stable.append((i,"negative"))
    else:
        v=np.r_[R[i],off[i]]
        s=v[np.flatnonzero(v)[0]]
        q=v/s
        j=next((j for j,t in enumerate(forms) if np.array_equal(q,t)),None)
        if j is None: j=len(forms); forms.append(q)
        mapping[i]=(j,s)
Q2=np.array(forms); m2=len(forms); r=len(inds)
H2=np.zeros((13,m2+r)); hc2=np.zeros(13)
for i in range(13):
    if p2l[i]>=0:
        H2[i,m2:]=R[i]; hc2[i]=off[i]
    elif p2u[i]<=0: pass
    else:
        j,s=mapping[i]
        H2[i,j]=abs(s)/2
        H2[i,m2:]=R[i]/2; hc2[i]=off[i]/2
B3=D["src_W3"]@H2; d3=D["src_W3"]@hc2+D["src_b3"]
Ct=B3[:,m2:]
carinds=list(sm(Ct.T).rref()[1])
Car=Ct[carinds]
carcols=list(sm(Car).rref()[1])
Ts=sm(Ct[:,carcols])*sm(Car[:,carcols]).inv()
assert Ts*sm(Car)==sm(Ct)
T=arr(Ts)
print("basis p2 rows",inds)
print("p2 recovery matrix R:\n",R, "\np2 recovery offset",off)
print("stable second-layer units",stable)
print("second-layer abs groups",mapping)
print("canonical second-layer forms in basis t:\n",Q2)
print("number of second-layer abs channels",m2)
print("carrier rank for third preactivations",len(carinds), "rows",carinds)
print("required triangle layer 4 channels",m2+len(carinds))
print("carrier coefficient matrix:\n",Car)
print("third preactivation coefficients on [abs second forms, t]:\n",B3)
print("third preactivation offset",d3)
assert m2+len(carinds)<=13
np.savez("/work/algebra2.npz",inds=inds,C=C,dc=dc,R=R,off=off,tl=tl,tu=tu,
    Q2=Q2,H2=H2,hc2=hc2,B3=B3,d3=d3,Car=Car,T=T,
    fl=fl,fu=fu,p2l=p2l,p2u=p2u)
