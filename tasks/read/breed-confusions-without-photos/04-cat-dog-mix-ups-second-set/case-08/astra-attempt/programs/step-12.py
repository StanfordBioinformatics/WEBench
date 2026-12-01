# WHY: Inspect shared strong class-head connections to distinguish pairwise mixing from four-cycle alternatives.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=np.array(W["fc2_w"])
for name,X in [("fc2",A),("fc2_fc1",A@W["fc1_w"])]:
    X=X-X.mean(0)
    order=np.argsort(X,axis=0)
    counts=np.zeros((8,8))
    strength=np.zeros((8,8))
    for k in range(X.shape[1]):
        i,j=order[-2:,k]
        counts[i,j]+=1; counts[j,i]+=1
        # Gap between the second- and third-ranked coefficients.
        gap=max(0.,X[order[-2,k],k]-X[order[-3,k],k])
        strength[i,j]+=gap; strength[j,i]+=gap
    print("\n",name,"top-two counts\n",counts.astype(int))
    print("top-two gap mass\n",strength)
    P=np.maximum(X,0)
    G=P@P.T
    print("positive coefficient cosine\n",
          G/np.sqrt(np.outer(np.diag(G),np.diag(G))))
