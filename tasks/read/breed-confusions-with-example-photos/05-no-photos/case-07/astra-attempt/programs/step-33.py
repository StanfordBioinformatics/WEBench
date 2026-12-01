# WHY: Inspect which output rows share positive support in head-weight columns.
# This is a weight-only structural diagnostic, not a fit to observed behavior.
import numpy as np
F=np.asarray(W["fc2_w"])
H=F@W["fc1_w"]
for name,M in [("fc2",F),("fc2 @ fc1",H)]:
    order=np.argsort(M,axis=0)[::-1]
    print("\n",name)
    for quad in [[0,1,3,4],[2,5,6,7]]:
        C=np.zeros((8,8))
        counts=np.zeros((8,8),int)
        top_counts=np.zeros(8,int)
        for k in range(M.shape[1]):
            a,b=order[:2,k]
            if a in quad and b in quad:
                gap=M[b,k]-M[order[2,k],k]
                C[a,b]+=max(0,gap); C[b,a]+=max(0,gap)
                counts[a,b]+=1; counts[b,a]+=1
            if order[0,k] in quad: top_counts[order[0,k]]+=1
        print("quad",quad,"top-output counts",top_counts[quad])
        print("top-two pair counts\n",counts[np.ix_(quad,quad)])
        print("top-two gap weights\n",np.round(C[np.ix_(quad,quad)],3))
    for j in range(8):
        margin=M[j]-np.max(np.delete(M,j,axis=0),axis=0)
        ids=np.argsort(margin)[-5:][::-1]
        print("unit",j,"specialist columns",ids,
              "contrasts",np.round(margin[ids],3))
        print(np.round(M[:,ids].T,3))
