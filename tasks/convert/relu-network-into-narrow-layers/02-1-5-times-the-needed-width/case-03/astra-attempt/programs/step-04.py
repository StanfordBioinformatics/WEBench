# WHY: Construct weights analytically from ReLU identities and whole-box bounds; no network evaluation or fitting.
import numpy as np
s = np.load('/work/source_arrays.npz')
a = np.load('/work/algebra.npz')
def pow2ceil(v):
    return np.exp2(np.ceil(np.log2(np.maximum(v, 1.0))))
def bounds(M,b,lo,hi):
    P,N=np.maximum(M,0),np.minimum(M,0)
    return P@lo+N@hi+b, P@hi+N@lo+b

R1,d1,D1 = (a[k] for k in ('R1','d1','D1'))
R2,d2,D2 = (a[k] for k in ('R2','d2','D2'))
R3,d3,D3 = (a[k] for k in ('R3','d3','D3'))
n1,n2,n3=len(R1),len(R2),len(R3)
assert (n1,n2,n3)==(10,9,6)
B1=np.maximum(np.abs(a['pl1']),np.abs(a['pu1']))
B2=np.maximum(np.abs(a['pl2']),np.abs(a['pu2']))
B3=np.maximum(np.abs(a['pl3']),np.abs(a['pu3']))
S1=2*pow2ceil(B1)
S2=pow2ceil(B2)
S4=2*S2
eps=2.0**-30

lo,hi=s['box_lo'],s['box_hi']
mid=(lo+hi)/2
Sx=pow2ceil(2*(hi-lo))
xoffset=mid-Sx/2

A1=np.zeros((17,5)); b1=np.zeros(17)
A1[:n1]=R1/S1[:,None]; b1[:n1]=d1/S1
A1[n1:n1+5]=np.diag(1/Sx)
b1[n1:n1+5]=.5-mid/Sx

# h1 = H1*g1 + h1const in exact arithmetic on the box.
H1=np.zeros((14,17))
H1[:,:n1]=.5*np.abs(D1)*S1[None,:]
H1[:,n1:n1+5]=.5*s['src_W1']*Sx[None,:]
h1const=.5*(s['src_W1']@xoffset+s['src_b1'])
P2=R2@H1
q2=R2@h1const+d2

A2=np.zeros((11,17)); b2=np.zeros(11)
A2[:n2]=eps*P2/S2[:,None]
b2[:n2]=eps*q2/S2
A3=np.zeros((11,11)); b3=np.zeros(11)
A3[:n2,:n2]=-np.eye(n2)

# p3 = Cabs*|p2| + Clin*p2 + d3.
Cabs=.5*R3@np.abs(D2)
Clin=.5*R3@D2
ll,lu=bounds(Clin,d3,a['pl2'],a['pu2'])
Sl=4*pow2ceil(np.maximum(np.abs(ll),np.abs(lu)))

A4=np.zeros((15,11)); b4=np.zeros(15)
A4[:n2,:n2]=-np.eye(n2)/(2*eps)
A4[n2:,:n2]=-Clin*S2[None,:]/(eps*Sl[:,None])
b4[n2:]=.5+d3/Sl

# Recover approximate representative third-layer preactivations from g4.
P3=np.zeros((n3,15))
P3[:,:n2]=Cabs*S4[None,:]
P3[:,n2:]=np.diag(Sl)
q3=-Sl/2

Oabs=.5*s['src_V']@np.abs(D3)
Olin=.5*s['src_V']@D3
ol,ou=bounds(Olin,np.zeros(2),a['pl3'],a['pu3'])
Bout=np.maximum(np.abs(ol),np.abs(ou))
shift=2*pow2ceil(Bout+1)

A5=np.zeros((11,15)); b5=np.zeros(11)
A5[:n3]=P3; b5[:n3]=q3
A5[n3:n3+2]=Olin@P3
b5[n3:n3+2]=Olin@q3+shift
V=np.zeros((2,11))
V[:,:n3]=Oabs
V[:,n3:n3+2]=np.eye(2)
c=s['src_c']-shift

target=dict(A1=A1,b1=b1,A2=A2,b2=b2,A3=A3,b3=b3,
            A4=A4,b4=b4,A5=A5,b5=b5,V=V,c=c)
assert all(t.dtype==np.float64 and np.all(np.isfinite(t)) for t in target.values())
assert max(np.max(np.abs(t)) for t in target.values())<=1e15
np.savez('/work/answer.npz',**target)

# Analytic error of decoding the two opposite-sign Snake layers.
# | -Snake(-Snake(t)) - t | <= 2*(|t|+t^2)*t^2.
p2err=2*S2*eps**2*(1+eps)
p3err=np.abs(R3)@np.abs(D2)@p2err
yerr=np.abs(s['src_V'])@np.abs(D3)@p3err
g1bound=np.zeros(17)
g1bound[:n1]=B1/S1
g1bound[n1:n1+5]=.5+(hi-lo)/(2*Sx)
z2bound=np.zeros(11); z2bound[:n2]=eps*B2/S2
g2bound=z2bound+z2bound**2
z3bound=g2bound
g3bound=z3bound+z3bound**2
g4bound=np.empty(15)
g4bound[:n2]=(B2+p2err)/S4
g4bound[n2:]=.5+(np.maximum(np.abs(ll),np.abs(lu))+np.abs(Clin)@p2err)/Sl
g5bound=np.zeros(11)
g5bound[:n3]=B3+p3err
g5bound[n3:n3+2]=shift+Bout+np.abs(Olin)@p3err

np.savez('/work/construction_bounds.npz',
    eps=eps,S1=S1,S2=S2,S4=S4,Sl=Sl,shift=shift,
    g1bound=g1bound,z2bound=z2bound,g2bound=g2bound,
    z3bound=z3bound,g3bound=g3bound,g4bound=g4bound,g5bound=g5bound,
    p2err=p2err,p3err=p3err,yerr=yerr)
print("Saved /work/answer.npz")
print("Largest weight:",max(np.max(np.abs(t)) for t in target.values()))
print("Snake scale:",eps)
print("Triangle layer 1 maximum absolute preactivation bound:",np.max(g1bound))
print("Triangle layer 4 maximum absolute preactivation bound:",np.max(g4bound))
print("Output carry shifts:",shift)
print("Real-arithmetic Snake contribution to absolute output error:",yerr)
