# WHY: Construct a rank-one, single-row replacement from a stated geometric mechanism.
# The direction uses feature means; neuron choice and gain use weights only.
import numpy as np, json
w=np.load('/work/weights.npz')
A=w['fc1_w']; b=w['fc1_b']; C=w['fc2_w']; d=w['fc2_b']
m=np.load('/work/angular_moments.npz')
t=m['t']; bg=m['bg']
cosine=float(t@bg)
kappa=1.0+0.25*(1.0/cosine-1.0)
normal=t-kappa*bg
normal/=np.linalg.norm(normal)

dest=1
other=np.array([0,2,3])
advantage=C[dest]-np.max(C[other],axis=0)
Abar=np.column_stack([A,b])
# For nonnegative augmented features, this bounds the pairwise-logit
# perturbation from silencing each neuron, per unit feature norm.
removal_bound=np.ptp(C,axis=0)*np.linalg.norm(np.maximum(Abar,0),axis=1)
global_margin_bound=(
    np.max(np.linalg.norm(C[dest]-C[other],axis=1))
    *np.linalg.norm(Abar,ord=2)
    +np.max(np.abs(d[dest]-d[other]))
)
eligible=np.flatnonzero(advantage>0)
gain=128.0*global_margin_bound/advantage[eligible]
eligible=eligible[gain<1e5]
j=int(eligible[np.argmin(removal_bound[eligible])])
gain=float(128.0*global_margin_bound/advantage[j])
newrow=np.r_[gain*normal,0.0]
U=np.zeros((128,1),dtype=np.float64); U[j,0]=1.0
V=(newrow-Abar[j])[None,:].astype(np.float64)
assert U.shape==(128,1) and V.shape==(1,129)
assert np.isfinite(V).all() and np.max(np.abs(V))<=1e6
np.savez('/work/answer.npz',U=U,V=V)
design={'unit':j,'cosine':cosine,'kappa':kappa,'gain':gain,
        'minimum_destination_advantage':float(advantage[j]),
        'removal_bound':float(removal_bound[j]),
        'rule':'unit target/background contrast, quarter-margin angular safeguard; single-row replacement'}
with open('/work/design.json','w') as f:json.dump(design,f,indent=2)
print(design)
print('Chosen output column',C[:,j])
print('Smallest eligible removal bounds:')
for q in eligible[np.argsort(removal_bound[eligible])[:8]]:
    print(int(q),float(removal_bound[q]),float(advantage[q]))
print('Max absolute U,V:',np.max(np.abs(U)),np.max(np.abs(V)))
print('Edit rank:',np.linalg.matrix_rank(U@V))
