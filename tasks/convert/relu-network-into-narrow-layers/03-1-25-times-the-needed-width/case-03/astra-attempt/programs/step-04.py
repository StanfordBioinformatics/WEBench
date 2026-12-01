# WHY: Write target weights from the algebraic conversion, without behavior-based fitting.
import numpy as np
D=np.load("/work/source_copy.npz")
E=np.load("/work/algebra1.npz")
F=np.load("/work/algebra2.npz")
def interval(M,l,u,b=None):
    low=np.maximum(M,0)@l+np.minimum(M,0)@u
    high=np.maximum(M,0)@u+np.minimum(M,0)@l
    if b is not None: low+=b; high+=b
    return low,high
def scale_to_half(maxabs):
    return np.exp2(-np.ceil(np.log2(2*np.maximum(maxabs,1e-100))))
Q=E["Q"]; m1=len(Q)
lo,hi=D["box_lo"],D["box_hi"]
ql,qu=interval(Q[:,:5],lo,hi,Q[:,5])
sabs1=scale_to_half(np.maximum(abs(ql),abs(qu)))
scarr1=scale_to_half(hi-lo+1)
s1=np.r_[sabs1,scarr1]
A1=np.zeros((14,5)); b1=np.zeros(14)
A1[:m1]=sabs1[:,None]*Q[:,:5]; b1[:m1]=sabs1*Q[:,5]
A1[m1:m1+5]=np.diag(scarr1); b1[m1:m1+5]=scarr1*(1-lo)
# Original features [|q1|, x] = F1*g1 + d1.
F1=np.zeros((m1+5,14)); F1[:,:m1+5]=np.diag(1/s1)
d1=np.r_[np.zeros(m1),lo-1]
C,dc=F["C"],F["dc"]
tl,tu=F["tl"],F["tu"]; r=len(tl)
mid=(tl+tu)/2
s2=scale_to_half((tu-tl)/2)
eps=2.0**-44
A2=np.zeros((9,14)); b2=np.zeros(9)
A2[:r]=eps*s2[:,None]*(C@F1)
b2[:r]=eps*s2*(C@d1+dc-mid)
A3=np.eye(9); b3=np.zeros(9)
Q2=F["Q2"]; m2=len(Q2); Car=F["Car"]; rc=len(Car)
lq,uq=interval(Q2[:,:r],tl,tu,Q2[:,r])
lc,uc=interval(Car,tl,tu)
sabs4=scale_to_half(np.maximum(abs(lq),abs(uq)))
shift4=1-lc
scarr4=scale_to_half(uc+shift4)
U4=np.vstack([Q2[:,:r],Car])
d4=np.r_[Q2[:,r],shift4]
s4=np.r_[sabs4,scarr4]
A4=np.zeros((13,9)); b4=np.zeros(13)
A4[:m2+rc,:r]=s4[:,None]*U4/(eps*s2[None,:])
b4[:m2+rc]=s4*(U4@mid+d4)
# Recover third source preactivations from the ideal fourth-layer features.
K3=np.zeros((10,13))
K3[:,:m2]=F["B3"][:,:m2]/sabs4[None,:]
K3[:,m2:m2+rc]=F["T"]/scarr4[None,:]
d3=F["d3"]-F["T"]@shift4
# Group proportional third-layer affine forms exactly as present in the source.
forms=[]; groups=[]; factors=[]; reps=[]
for i in range(10):
    v=np.r_[D["src_W3"][i],D["src_b3"][i]]
    s=v[np.flatnonzero(v)[0]]; q=v/s
    j=next((j for j,t in enumerate(forms) if np.array_equal(t,q)),None)
    if j is None:
        j=len(forms); forms.append(q); reps.append(i)
    groups.append(j); factors.append(s)
m3=len(forms)
A5=np.zeros((9,13)); b5=np.zeros(9); V=np.zeros((2,9))
for j,i in enumerate(reps):
    A5[j]=K3[i]/factors[i]; b5[j]=d3[i]/factors[i]
for i,j in enumerate(groups):
    V[:,j]+=0.5*D["src_V"][:,i]*abs(factors[i])
L=0.5*D["src_V"]@K3
dlin=D["src_c"]+0.5*D["src_V"]@d3
# Triangle outputs always lie in [0,1], so these two carriers stay positive.
shift5=1+np.maximum(-L,0).sum(axis=1)
A5[m3:m3+2]=L; b5[m3:m3+2]=shift5
V[:,m3:m3+2]=np.eye(2); c=dlin-shift5
assert m3+2<=9
out=dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,
         A4=A4,b4=b4,A5=A5,b5=b5,V=V,c=c)
for k,v in out.items():
    assert v.dtype==np.float64 and np.isfinite(v).all() and np.max(abs(v))<=1e15
np.savez("/work/answer.npz",**out)
np.savez("/work/conversion_meta.npz",F1=F1,d1=d1,s1=s1,s2=s2,mid=mid,eps=eps,
    U4=U4,d4=d4,s4=s4,K3=K3,d3=d3,groups=groups,factors=factors,reps=reps,
    sabs4=sabs4,scarr4=scarr4,shift4=shift4,shift5=shift5)
print("used channels:",m1+5,r,r,m2+rc,m3+2)
print("Snake scale:",eps)
print("maximum coefficient magnitudes:",{k:float(np.max(abs(v))) for k,v in out.items()})
print("third-layer groups:",groups)
print("output carrier shifts:",shift5)
# Uniform real-arithmetic approximation bound from |Snake(z)-z| <= z^2.
norm_bound=s2*(tu-tl)/2
e_norm=eps*norm_bound
snake_delta=e_norm**2+(e_norm+e_norm**2)**2
dt=snake_delta/(eps*s2)
M=np.abs(F["B3"][:,:m2])@np.abs(Q2[:,:r])+np.abs(F["B3"][:,m2:])
dy=np.abs(D["src_V"])@M@dt
print("uniform decoded-basis error bound:",dt)
print("uniform real-arithmetic output error bound:",dy)
# Ideal preactivation ranges for the fourth layer, before approximation.
l4,u4=interval(s4[:,None]*U4,tl,tu,s4*d4)
print("ideal layer-4 preactivation bounds:\n",np.c_[l4,u4])
