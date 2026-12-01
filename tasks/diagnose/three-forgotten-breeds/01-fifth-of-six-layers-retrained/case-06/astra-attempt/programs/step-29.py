# WHY: Compare constrained signed class mixtures against conv5 weights/biases only; EXECUTE results are not used.
import numpy as np, itertools, time
from scipy.optimize import lsq_linear
z=np.load('/work/weights.npz'); paths=np.load('/work/signpaths.npz')
B=z['conv5_w'][:,:,0,:]; occ=np.array([5,6,7,8,7,6,5])/8
a=(B*occ).sum((1,2))
b=z['conv5_b']
trip=list(itertools.combinations(range(16),3))
results=[]
for key in ['all_all_all','positive_all_all','positive_positive_all','gate_soft_all']:
    G=paths[key].copy()
    G-=G.mean(0)
    G/=np.linalg.norm(G,axis=1,keepdims=True)
    for reg in [.001,.03,.3]:
        X=np.column_stack([-a,np.ones(128),G.T])
        # Equality-like row enforces net redistribution; final rows regularize mixture coefficients.
        X=np.vstack([X,np.r_[0.,0.,np.ones(16)*10],
                     np.column_stack([np.zeros((16,2)),np.sqrt(reg)*np.eye(16)])])
        y=np.r_[b,0.,np.zeros(16)]
        rec=[]
        for t in trip:
            lo=np.r_[.55,-.25,np.zeros(16)]
            hi=np.r_[.95,.10,np.full(16,np.inf)]
            lo[2+np.array(t)]=-np.inf; hi[2+np.array(t)]=0
            sol=lsq_linear(X,y,bounds=(lo,hi),method='bvls',tol=1e-9,max_iter=100)
            rec.append((2*sol.cost,t,sol.x))
        rec.sort(key=lambda q:q[0])
        print('\n',key,'regularization',reg)
        for loss,t,c in rec[:8]:
            print(t,'loss',round(loss,4),'m/beta',np.round(c[:2],3),
                  'negative coefficients',np.round(c[2+np.array(t)],3))
        results.append((key,reg,rec))
# Preserve numerical weight-only comparison for later inspection.
np.savez('/work/mixture_comparison.npz',
         losses=np.array([[q[0] for q in sorted(rec,key=lambda x:x[1])] for _,_,rec in results]),
         triplets=np.array(trip), keys=np.array([f'{key}:{reg}' for key,reg,_ in results]))
