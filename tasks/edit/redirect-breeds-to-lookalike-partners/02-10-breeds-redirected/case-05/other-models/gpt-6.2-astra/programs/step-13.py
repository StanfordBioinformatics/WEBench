# WHY: Write the merged discriminants by analytic weight geometry, retaining all 20 rows and suppressing the redirected units.
import numpy as np
from scipy.special import ndtr

def pdf(x):
    return np.exp(-0.5*x*x)/np.sqrt(2*np.pi)

def rowcos(x):
    x=x/np.linalg.norm(x,axis=1,keepdims=True)
    return x@x.T

a=np.array(W["fc2_w"],dtype=np.float64)
b=np.array(W["fc2_b"],dtype=np.float64)
a-=a.mean(0)
b-=b.mean()
B=W["fc1_w"]; C=W["conv6_w"]
s,t=W["redirect"].astype(int).T
J,H=a.shape
e=np.eye(J)
# A signed contrast is half the target-minus-source weight. Place a small
# extra share of the barycenter on the member subject to the tighter gate.
F=(e[t]-e[s])/2
M=.585*e[t]+.415*e[s]
D=F@a

# Give channel directions both an isotropic part and a part coherent with
# conv6 filters. G and U are inner products and cosines of incoming rows.
R=.50*np.eye(B.shape[1])+.25*(rowcos(C.reshape(len(C),-1))+rowcos(C.sum(axis=(2,3))))
G=B@R@B.T
G/=G.diagonal().mean()
sd=np.sqrt(G.diagonal())
U=G/(sd[:,None]*sd)
# Common-mode alignment of each incoming row. The global factor is the
# pooled mean / pre-rectification scale suggested by the scale probe.
r=.36*B.sum(1)/sd
p=ndtr(r)
n=sd*pdf(r)
mass=n+sd*r*p
mass_unit=mass.mean()

# Signed and dyad dictionaries in Gram form. These factors treat a ramp
# as containing oriented (slope) and unoriented (bend) evidence.
L=G*(p[:,None]*p)
E=.25*(n[:,None]*n)*U**2
qu=D@(p[:,None]*G)/sd    # contrast direction dotted with each unit row
sig2=np.sum((D@L)*D,axis=1)
delta=np.sqrt(sig2+.5**2)
q0=D@mass+(F@b)/2.
z=.70*q0/delta
slope=2*ndtr(z)-1
bend=pdf(z)/delta

# Alignment with the smoothed unsigned contrast's rank-one dyad.
dyad_rhs=(.5*n*bend[:,None])*qu**2
# First-order contraction of the original contrast's own dyad with its
# signed direction. Retain only part, regularizing toward signed neutrality.
qEq=np.sum(.5*n*D*qu**2,axis=1)
coupling=2*bend[:,None]*(D*n*qu/(sd*p)+(((z**2-1)/delta**2)*qEq)[:,None]*D)
V=np.linalg.solve(E+.70*L+.025*np.eye(H),
                  (dyad_rhs+.70*.60*(coupling@L)).T).T

# Approximate class metric in the original row span. Fix its mass scale
# by the relation of row offsets to squared discriminant lengths.
K0=a@(.5*np.eye(H)+.5*rowcos(B))@a.T
k=K0.diagonal()-K0.diagonal().mean()
K=(-2*(k@a.sum(1))/(k@k))*K0
P=M-np.linalg.solve(F@K@F.T+13.*np.eye(len(s)),F@K@M.T).T@F
lda_offset=.5*(P@K.diagonal()-(P@K@M.T).diagonal())

# Combine the signed parts. Calibrate the signless offset in units of
# total fc1 mass, so a change of feature scale need not change the merge.
lda_share=.40
coeff=M+lda_share*(P-M)+((1-lda_share)*slope)[:,None]*F
or_offset=(2*delta*pdf(z)+(.70*q0-q0)*slope)/mass_unit
beta=.93
shift=lda_share*lda_offset+(1-lda_share)*or_offset-beta*(V@mass)/mass_unit
w_target=coeff@a+beta*V+shift[:,None]/H
b_target=coeff@b
new_w=np.empty_like(a)
new_b=np.empty_like(b)
new_w[t]=new_w[s]=w_target
new_b[t]=b_target
new_b[s]=b_target-10000.
np.savez("/work/answer.npz",new_fc2_w=new_w,new_fc2_b=new_b)
print("pair rows covered:",sorted(np.r_[s,t]))
print("written shapes:",new_w.shape,new_b.shape)
print("target row norms:",np.round(np.linalg.norm(w_target,axis=1),3))
print("metric scale:",(-2*(k@a.sum(1))/(k@k)))
print("bias gaps:",np.unique(new_b[t]-new_b[s]))
