# WHY: Compare heads under positive hidden-unit rescaling and common-logit invariance using a weight-only objective.
import numpy as np
from scipy.optimize import minimize
Z=np.load("/work/weight_analysis.npz")
A1,A2,D1,D2=(Z[k] for k in ("A1","A2","D1","D2"))
T1=A1+1.25*D1[8]; T2=A2+1.25*D2[8]
P=np.eye(12)-np.ones((12,12))/12
T2=P@T2
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for mean_weight in [0.,1.,4.,16.]:
    # A positive-definite, explicitly weight-space metric emphasizing the constant column direction.
    q=np.r_[np.ones(128)/np.sqrt(128),0.]
    G=np.eye(129)+mean_weight*np.outer(q,q)
    for j in [-1]+list(range(10)):
        B1=A1 if j==-1 else A1+D1[j]
        B2=P@(A2 if j==-1 else A2+D2[j])
        # Positive rescaling preserves a ReLU neuron's parametrization.
        def obj(z):
            d=np.exp(z[:128]); out=np.exp(z[-1])
            E1=d[:,None]*B1-T1
            E2=out*B2.copy()
            E2[:,:128]/=d[None,:]
            E2-=T2
            # Normalize both layers by the corresponding reference squared norm.
            return np.sum((E1@G)*E1)/np.sum((T1@G)*T1)+np.sum(E2**2)/np.sum(T2**2)
        res=minimize(obj,np.zeros(129),method="L-BFGS-B",
                     bounds=[(-1.5,1.5)]*128+[(-1.5,1.5)],
                     options={"maxiter":200,"ftol":1e-10})
        print("metric",mean_weight,"candidate",j,"aligned distance",res.fun,"output scale",np.exp(res.x[-1]))
