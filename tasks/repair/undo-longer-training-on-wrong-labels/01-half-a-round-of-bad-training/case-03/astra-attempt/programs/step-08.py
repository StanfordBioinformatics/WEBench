# WHY: Inspect head weight products and class-contrast geometry, without evaluating any network or feature vector.
import numpy as np
Z=np.load('/work/saturated_model.npz')
A=W['fc1_w']; B=W['fc2_w']; u=Z['u']; delta=Z['delta']
A0=A-u[:,None]; B0=B+delta[:,None]
src=[0,4,5,8,9,11]; dst=[3,10]; ref=[1,2,6,7]
for name,AA,BB in [('supplied',A,B),('location-and-transfer correction',A0,B0)]:
    # Remove common output-logit and uniform input-coordinate directions.
    BC=BB-BB.mean(0)
    AC=AA-AA.mean(1,keepdims=True)
    P=BC@AC
    nB=np.linalg.norm(BC,axis=1)
    amp=np.linalg.norm(P,axis=1)/nB
    print(name)
    print('class-centered output row norms',np.round(nB,4))
    print('nonconstant first-layer amplification',np.round(amp,4))
    print('role means',np.round([amp[src].mean(),amp[dst].mean(),amp[ref].mean()],4))
    print('input-coordinate-mean contraction',np.round(BC@AA.mean(1),5))
# Compare source-target contrasts with contrasts among unaffected classes.
for aa,bb in [(0,3),(5,3),(8,3),(4,10),(9,10),(11,10),(1,2),(6,7),(1,6),(2,7)]:
    v=B0[aa]-B0[bb]
    AC=A0-A0.mean(1,keepdims=True)
    print('contrast',aa,bb,'amplification',np.linalg.norm(v@AC)/np.linalg.norm(v))
