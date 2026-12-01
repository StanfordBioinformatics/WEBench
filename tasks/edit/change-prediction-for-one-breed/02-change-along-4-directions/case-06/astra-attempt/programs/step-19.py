# WHY: Construct a stated one-shot geometric projection edit from feature means/covariance.
# No example-wise head evaluation, behavioral loss, regression onto data, or candidate search is performed.
import numpy as np
D=np.load("/work/weights.npz")
A,b,C=D["fc1_w"],D["fc1_b"],D["fc2_w"]
M=np.load("/work/measured.npz")
P=[np.load(f"/work/pass_{i}.npz") for i in range(4,16)]
Ga=np.concatenate([p["source__features"] for p in P])
Ha=np.concatenate([p["source__hidden"] for p in P])
La=np.concatenate([p["source__outputs"] for p in P])
ids=np.load("/work/augmentation_meta.npz")["ids"]
G=np.concatenate([M["G"],Ga])
H=np.concatenate([M["H"],Ha])
L=np.concatenate([M["L"],La])
photo=np.concatenate([np.arange(36),ids])
B=M["B"][photo]
np.savez("/work/all_measurements.npz",G=G,H=H,L=L,B=B,photo=photo)

# Feature concentration is summarized independently of feature magnitude.
mass=G.sum(axis=1)
X=G/mass[:,None]
mu_t=X[B==9].mean(axis=0)
mass_t=mass[B==9].mean()
# Background: one half close breeds, one half unrelated breeds; equal weight per breed.
w=np.zeros(len(G))
close=[8,10,11]
other=[i for i in range(16) if i not in [8,9,10,11]]
for breed in close:
    w[B==breed]=0.5/(len(close)*np.sum(B==breed))
for breed in other:
    w[B==breed]=0.5/(len(other)*np.sum(B==breed))
mu_b=w@X
Xc=X-mu_b
cov=(Xc*w[:,None]).T@Xc

# Fixed soft removal of background covariance directions.
# The ridge is four times the average coordinate variance, not behavior-tuned.
ridge=4.0*np.trace(cov)/128
delta=mu_t-mu_b
direction=delta-cov@np.linalg.solve(cov+ridge*np.eye(128),delta)
direction=direction/(direction@delta)
# A homogeneous midpoint gate: feature-mass scaling is retained, not fitted.
threshold=0.5
key=(direction-(direction@mu_b+threshold)*np.ones(128))/mass_t
gain=32.0

# Weight-only routing. Positive coefficients let all three ReLUs share the same gate.
J=np.array([76,100,103])
routing_matrix=C[np.array([0,1,3])[:,None],J[None,:]]-C[2,J][None,:]
routing=np.linalg.solve(routing_matrix,np.array([0.,1.,0.]))
assert np.all(routing>0)
relative=(C[:,J]@routing)-(C[2,J]@routing)
assert np.allclose(relative,[0.,1.,0.,0.],atol=1e-12)
U=np.zeros((128,4),dtype=np.float64)
V=np.zeros((4,129),dtype=np.float64)
for k,j in enumerate(J):
    U[j,k]=1.
    V[k,:128]=gain*routing[k]*key-A[j]
    V[k,128]=-b[j]
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<=1e6
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design.npz",mu_t=mu_t,mu_b=mu_b,cov=cov,
         ridge=ridge,direction=direction,key=key,mass_t=mass_t,
         threshold=threshold,gain=gain,J=J,routing=routing)
print("Constructed /work/answer.npz; rank bound",len(J))
print("routing rows",J,"coefficients",routing,"relative logit direction",relative)
print("summary ridge",ridge,"target mean feature mass",mass_t)
print("replaced rows' measured mean activations",H[:,J].mean(axis=0))
print("replaced rows' measured maximum activations",H[:,J].max(axis=0))
print("factor max magnitudes",np.abs(U).max(),np.abs(V).max())
print("singular values of edit",np.linalg.svd(U@V,compute_uv=False)[:6])
