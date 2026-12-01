# WHY: Construct target weights by algebraic ReLU identities and box bounds.
# All calculations below concern coefficients or domain bounds, not pointwise network evaluations.
import numpy as np
S = np.load("/work/source_arrays.npz")
W1,b1s = S["src_W1"],S["src_b1"]
W2,b2s = S["src_W2"],S["src_b2"]
W3,b3s = S["src_W3"],S["src_b3"]
Vs,cs = S["src_V"],S["src_c"]
lo,hi = S["box_lo"],S["box_hi"]

def pow2ceil(x):
    x=np.asarray(x,dtype=np.float64)
    return np.exp2(np.ceil(np.log2(np.maximum(x, np.finfo(float).tiny))))

def proportional_groups(M, indices):
    reps=[]; group={}; ratio={}
    for j in indices:
        found=False
        for k,r in enumerate(reps):
            nz=np.flatnonzero(M[r])
            if len(nz):
                rho=M[j,nz[0]]/M[r,nz[0]]
                if np.array_equal(M[j],rho*M[r]):
                    group[j]=k; ratio[j]=rho; found=True
                    break
        if not found:
            group[j]=len(reps); ratio[j]=1.0; reps.append(j)
    return reps,group,ratio

lower=np.maximum(W1,0)@lo+np.minimum(W1,0)@hi+b1s
upper=np.maximum(W1,0)@hi+np.minimum(W1,0)@lo+b1s
positive=np.flatnonzero(lower>=0)
negative=np.flatnonzero(upper<=0)
unstable=np.flatnonzero((lower<0)&(upper>0))
F1=np.column_stack([W1,b1s])
r1,gp1,rho1=proportional_groups(F1,unstable)
na=len(r1); nf=na+5
assert nf<=16
s1=pow2ceil(2*np.maximum(np.abs(lower[r1]),np.abs(upper[r1])))

# Features q consist of normalized absolute affine forms, followed by (x+4)/8.
# The latter lie strictly between 0 and 1 throughout the input box.
assert np.all((lo+4)/8>0) and np.all((hi+4)/8<1)
B1=np.zeros((14,nf)); d1=np.zeros(14)
X=np.zeros((5,nf)); X[:,na:]=8*np.eye(5)
xoffset=-4*np.ones(5)
T1=W1@X
t1offset=b1s+W1@xoffset  # affine coefficient composition
for j in range(14):
    if j in positive:
        B1[j]=T1[j]; d1[j]=t1offset[j]
    elif j in negative:
        pass
    else:
        B1[j]=T1[j]/2
        B1[j,gp1[j]]+=abs(rho1[j])*s1[gp1[j]]/2
        d1[j]=t1offset[j]/2

# Affine second-layer coefficients in q.
P2=W2@B1
q2=W2@d1+b2s
F2=np.column_stack([P2,q2])
r2,gp2,rho2=proportional_groups(F2,range(14))
nb=len(r2)
assert nb+nf<=22
s2=pow2ceil(np.maximum(np.max(np.abs(P2[r2]),axis=1),np.abs(q2[r2])))
s2=np.maximum(s2,1.0)

# h2 = B2*g4 + d2, where g4 contains normalized |second preactivations|
# and copies of q. This is an exact coefficient identity.
B2=np.zeros((14,22)); d2=q2/2
for j in range(14):
    B2[j,gp2[j]]=abs(rho2[j])*s2[gp2[j]]/2
    B2[j,nb:nb+nf]=P2[j]/2
P3=W3@B2
q3=W3@d2+b3s

eps=2.0**-48
A1=np.vstack([np.eye(5),-np.eye(5)])/8
b1=np.zeros(10)
A2=np.zeros((18,10)); b2=np.zeros(18)
A2[:na,:5]=4*W1[r1]/s1[:,None]
A2[:na,5:]=-A2[:na,:5]
b2[:na]=b1s[r1]/s1
A2[na:na+5,:5]=np.eye(5)/2
A2[na:na+5,5:]=-np.eye(5)/2
b2[na:na+5]=0.5
A3=np.zeros((16,18)); b3=np.zeros(16)
A3[np.arange(nf),np.arange(nf)]=eps
A4=np.zeros((22,16)); b4=np.zeros(22)
A4[:nb,:nf]=P2[r2]/s2[:,None]/eps
b4[:nb]=q2[r2]/s2
A4[nb+np.arange(nf),np.arange(nf)]=1/eps

# At the last absolute-value layer, carry the four linear terms of
# V*relu(t) = (V*|t| + V*t)/2 using certified positive offsets.
L=Vs@P3/2
lb=Vs@q3/2
U4=np.zeros(22)
U4[:nb]=(np.sum(np.abs(P2[r2]),axis=1)+np.abs(q2[r2]))/s2
U4[nb:nb+nf]=1
carry_lower=lb+np.minimum(L,0)@U4
shift=pow2ceil(np.maximum(1.0,1-carry_lower))
assert np.all(carry_lower+shift>=1)
A5=np.zeros((14,22)); b5=np.zeros(14)
A5[:8]=P3; b5[:8]=q3
A5[8:12]=L; b5[8:12]=lb+shift
V=np.zeros((4,14)); V[:,:8]=Vs/2; V[:,8:12]=np.eye(4)
c=cs-shift

out=dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,
         A4=A4,b4=b4,A5=A5,b5=b5,V=V,c=c)
for name,a in out.items():
    assert a.dtype==np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a))<=1e15
np.savez("/work/answer.npz",**out)

# Uniform real-arithmetic error from softsign:
# |q - softsign(eps*q)/eps| <= eps*q_max^2.
qmax=np.r_[np.maximum(np.abs(lower[r1]),np.abs(upper[r1]))/s1,(hi+4)/8]
gain=np.abs(Vs)@np.abs(W3)@np.abs(W2)@np.abs(B1)
soft_error=gain@(eps*qmax*qmax)
np.savez("/work/design_certificate.npz", B1=B1,d1=d1,P2=P2,q2=q2,
         B2=B2,d2=d2,P3=P3,q3=q3,s1=s1,s2=s2,r1=r1,r2=r2,
         qmax=qmax,U4=U4,shift=shift,soft_error=soft_error,eps=eps)

print("First-layer interval lower bounds:",lower)
print("First-layer interval upper bounds:",upper)
print("Always active:",positive,"always inactive:",negative)
print("First-layer representatives:",r1,"feature count:",nf)
print("Second-layer representatives:",r2,"used layer-4 channels:",nb+nf)
print("First-layer group ratios:",rho1)
print("Second-layer group ratios:",rho2)
print("First triangle scales:",s1)
print("Second absolute-value scales:",s2)
print("Final carry offsets:",shift)
print("Certified final carry lower bounds:",carry_lower+shift)
print("Uniform softsign error bound per output:",soft_error)
print("Maximum tensor magnitudes:",{k:float(np.max(np.abs(v))) for k,v in out.items()})
