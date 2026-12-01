# WHY: Measure output-weight dominance and class-specific head geometry, using weights only.
import numpy as np
D=np.load("/work/head.npz"); F,b,A,a=[D[k] for k in ["F","b","A","a"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
print("Overall largest fc2 coefficient counts",np.bincount(np.argmax(F,axis=0),minlength=12))
print("Overall second-largest counts",np.bincount(np.argsort(F,axis=0)[-2],minlength=12))
for G in groups:
    Q=F[G]
    print("Group",G)
    print("within-group winner counts",np.bincount(np.argmax(Q,axis=0),minlength=4))
    print("positive winners",np.bincount(np.argmax(Q,axis=0)[Q.max(0)>0],minlength=4))
    print("pairwise dominance fractions\n",np.mean(Q[:,None,:]>Q[None,:,:],axis=2))
    for i in G:
        others=[j for j in range(12) if j!=i]
        margin=F[i]-np.max(F[others],axis=0)
        print(i,"top margins",np.sort(margin)[-10:],"sum positive",np.maximum(margin,0).sum())
# Head-space direction comparison: products are between supplied weight matrices, not network evaluations.
P=F@A
print("linear head-product correlations\n",np.corrcoef(P))
