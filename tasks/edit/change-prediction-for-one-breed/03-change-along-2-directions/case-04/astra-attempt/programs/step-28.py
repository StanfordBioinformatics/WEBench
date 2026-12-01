# WHY: Apply the stated moment-based conical gate and a weights-only output-cone construction; no network is executed or fitted.
import numpy as np
from scipy.optimize import nnls
from itertools import combinations

w=np.load('/work/weights.npz')
base=np.load('/work/source_base.npz')
ps=[np.load(f'/work/pass_{i}.npz') for i in range(4,25)]
g=np.concatenate([base['g']]+[p['source__features'] for p in ps])
h=np.concatenate([base['h']]+[p['source__hidden'] for p in ps])
o=np.concatenate([base['o']]+[p['source__outputs'] for p in ps])
breeds=np.tile(base['breeds'],10)
assert g.shape==(360,128)
np.savez('/work/source_all.npz',g=g,h=h,o=o,breeds=breeds)

# Fixed scale-invariant feature moments. Each of the 16 breeds has equal population weight.
mass=g.sum(axis=1,keepdims=True)
assert np.all(mass>0) and np.all(g>=0)
p=g/mass
means=np.array([p[breeds==b].mean(axis=0) for b in range(16)])
covs=np.array([np.cov(p[breeds==b],rowvar=False,bias=True) for b in range(16)])
mu=means.mean(axis=0)
between=means-mu
cov=covs.mean(axis=0)+between.T@between/16
ridge=np.trace(cov)/128
contrast=means[3]-mu
direction=np.linalg.solve(cov+ridge*np.eye(128),contrast)
direction/=contrast@direction
# For p=g/sum(g), direction.(p-mu)>1/2 iff gate.g>0.
gate=direction-(direction@mu+0.5)*np.ones(128)

A=np.c_[w['fc1_w'],w['fc1_b']]
B=w['fc2_w']
C=B-B.mean(axis=0,keepdims=True)
destination=2
desired=np.eye(4)[destination]-np.ones(4)/4
# The eligibility set is the dormant set already measured in the original 36 examples.
dormant=np.flatnonzero(base['h'].mean(axis=0)==0)
choices=[]
for j,k in combinations(dormant,2):
    coeff,res=nnls(C[:,[j,k]],desired)
    effect=C[:,[j,k]]@coeff
    margins=effect[destination]-effect[[0,1,3]]
    if coeff.min()>0 and margins.min()>0:
        choices.append((res,int(j),int(k),coeff))
assert choices
res,j,k,coeff=min(choices,key=lambda z:(z[0],z[1],z[2]))
effect=C[:,[j,k]]@coeff
coeff=coeff/np.min(effect[destination]-effect[[0,1,3]])
effect=C[:,[j,k]]@coeff

# Weight-only bound on original pairwise logit differences for nonnegative g.
bdiff=B[[0,1,3]]-B[destination]
L=np.max(np.abs(bdiff)@np.max(np.abs(w['fc1_w']),axis=1))
M=np.max(np.abs(w['fc2_b'][[0,1,3]]-w['fc2_b'][destination])+
         np.abs(bdiff)@np.abs(w['fc1_b']))
gain=100*(L+M+1)
U=np.zeros((128,2),dtype=np.float64)
V=np.zeros((2,129),dtype=np.float64)
for q,unit in enumerate([j,k]):
    newrow=np.r_[gain*coeff[q]*gate,0.0]
    delta=newrow-A[unit]
    scale=np.sqrt(max(1.0,np.max(np.abs(delta))))
    U[unit,q]=scale
    V[q]=delta/scale
assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<=1e6
np.savez('/work/answer.npz',U=U,V=V)
np.savez('/work/design.npz',means=means,covs=covs,population_mean=mu,
         population_covariance=cov,ridge=ridge,gate=gate,
         units=np.array([j,k]),coefficients=coeff,gain=gain)

# Diagnostics below are moment calculations only, not evaluations on individual features.
print("Chosen units:",j,k,"weight-only cone residual:",res)
print("Their source mean activation across all fixed views:",h[:,[j,k]].mean(axis=0))
print("Centered logit direction:",effect,"gain:",gain)
print("Ridge:",ridge,"gate coefficient range:",gate.min(),gate.max())
print("Projected normalized breed means relative to gate:")
print(np.round(means@gate,4))
print("Projected within-breed standard deviations:")
print(np.round([np.sqrt(max(0.0,gate@c@gate)) for c in covs],4))
print("Answer factor maxima:",np.abs(U).max(),np.abs(V).max())
print("Changed head rows:",np.flatnonzero(np.linalg.norm(U@V,axis=1)>0))
allx=np.concatenate([np.load('/work/examples.npy'),np.load('/work/augmented.npy')])
for q in range(23):
    np.save(f'/work/eval_{q:02d}.npy',allx[16*q:16*(q+1)])
print("Prepared 23 evaluation batches; answer written.")
