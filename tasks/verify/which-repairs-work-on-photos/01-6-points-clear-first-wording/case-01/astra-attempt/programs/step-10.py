# WHY: Compare incoming and outgoing weight edits at checkpoint-identified fault-sensitive hidden units; no inputs or activations are computed.
import numpy as np
from fractions import Fraction
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D=z['D1']; E=z['D2']
H=np.load('/work/checkpoint_fc2.npy')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
s2=np.linalg.svd(D[2],compute_uv=False)
s7=np.linalg.svd(D[7],compute_uv=False)
ratio=s7[0]/s2[0]
print("cand7/cand2 leading singular ratio",ratio,Fraction(float(ratio)).limit_denominator(10000))
ratio=np.sum(E[2,6]*E[7,6])/np.sum(E[7,6]**2)
print("cand2/cand7 white-dog output ratio",ratio,Fraction(float(ratio)).limit_denominator(10000))
for k in [25,29,50,101,1,24,37,59]:
    print("\nHidden unit",k)
    print("source B",B[:,k]);print("checkpoint B",H[:,k])
    for i in [0,1,2,5,6,7]:
        print("candidate",i,"B column",(B+E[i])[:,k],
              "incoming-row cosine to cand6",
              np.dot(A[k]+D[i,k],A[k]+D[6,k])/np.linalg.norm(A[k]+D[i,k])/np.linalg.norm(A[k]+D[6,k]))
# Compare row direction distortion, weighted by checkpoint outgoing-column norms.
w=np.linalg.norm(H[:,:128],axis=0)**2
for i in range(10):
    F=A+D[i]; T=A+D[6]
    cosine=np.sum(F*T,axis=1)/np.linalg.norm(F,axis=1)/np.linalg.norm(T,axis=1)
    print("candidate",i,"mean row cosine",cosine.mean(),"importance-weighted",np.sum(w*cosine)/w.sum(),
          "cosine quantiles",np.quantile(cosine,[0,.1,.5,.9,1]))
