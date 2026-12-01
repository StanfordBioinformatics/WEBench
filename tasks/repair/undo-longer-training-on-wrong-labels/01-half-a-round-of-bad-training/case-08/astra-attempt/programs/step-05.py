# WHY: Assess neuron-liveness safeguards and uncertainty in a weight-only drift estimator. No inputs, activations, or behavioral targets are used.
import numpy as np
from scipy.special import softmax
w=np.load('/work/weights.npz'); A=w['fc1_w']; B=w['fc2_w']; b=w['fc1_b']
src=[1,2,4,8,10,11]; dog=[1,2,11]; cat=[4,8,10]
Br=B.copy()
Br[src] += .026
for ss,tt in [(dog,5),(cat,9)]:
    Br[tt] -= .012 + .15*(Br[ss].mean(0)-Br[ss].mean())
astd=A.std(1); bstd=B.std(0); y=A.mean(1)
controls={
    'linear':np.column_stack([np.ones(128),astd,bstd]),
    'quadratic':np.column_stack([np.ones(128),astd,bstd,astd**2,bstd**2]),
    'lowstd':np.column_stack([np.ones(128),astd,bstd,np.maximum(.06-astd,0)]),
}
liveness=np.clip((astd**2-.05**2)/(.063**2-.05**2),0,1)
print("liveness quantiles",np.percentile(liveness,[0,10,25,50,75,100]))
for tau in [.075,.1,.15]:
    P=softmax(Br/tau,axis=0)
    F=np.column_stack([np.sum(P[ss]*(Br[ss]-Br[tt]),axis=0) for ss,tt in [(dog,5),(cat,9)]])
    for lname,L in [('none',np.ones(128)),('sqrt-live',np.sqrt(liveness)),('live',liveness)]:
        Fg=F*L[:,None]
        for cn,C in controls.items():
            X=np.column_stack([C,Fg])
            co=np.linalg.lstsq(X,y,rcond=None)[0]; r=y-X@co
            hat=np.sum(X*np.linalg.pinv(X).T,axis=1)
            drift=Fg@co[-2:]
            print(tau,lname,cn, "coeff",co[-2:].round(4),
                  "RMSE/LOO",np.round([np.sqrt(np.mean(r*r)),np.sqrt(np.mean((r/(1-hat))**2))],6),
                  "drift mean/std/range",np.round([drift.mean(),drift.std(),drift.min(),drift.max()],5))
# Record representative diagnostics, not a candidate network.
P=softmax(Br/.1,axis=0)
F=np.column_stack([np.sum(P[ss]*(Br[ss]-Br[tt]),axis=0) for ss,tt in [(dog,5),(cat,9)]])
C=controls['lowstd']; Fg=F*np.sqrt(liveness)[:,None]
co=np.linalg.lstsq(np.column_stack([C,Fg]),y,rcond=None)[0]
drift=Fg@co[-2:]
print("Neuron table: id, Amean, Astd, liveness, inferred drift, restored Amean")
for i in np.argsort(drift)[::4]:
    print(i,np.round([y[i],astd[i],liveness[i],drift[i],y[i]-drift[i]],5))
np.savez('/work/drift_diagnostics.npz',Br=Br,F=F,liveness=liveness,drift=drift,coeff=co)
