# WHY: Remove a weight-derived broad contrast and inspect residual class-weight relationships.
import numpy as np
D=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=D["fc2_w"]; A=A-A.mean(0)
s=np.array([1,-1,1,-1,-1,-1,1,1],float)
for name,V in [("fc2",A),("head_product",A@D["fc1_w"])]:
    for method in ["partition","top_pc"]:
        if method=="partition":
            axis=s@V
        else:
            axis=np.linalg.svd(V,full_matrices=False)[2][0]
        axis/=np.linalg.norm(axis)
        R=V-np.outer(V@axis,axis)
        G=R@R.T
        C=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
        print("\n",name,method)
        print("axis coefficients",V@axis)
        print("residual cosine",C)
        for group in [[0,4,5,7],[1,2,3,6]]:
            c=[j for j in group if j in [2,4,5,6]]
            d=[j for j in group if j not in c]
            print("group",group)
            print("pairing A",[(c[0],d[0]),(c[1],d[1])],
                  sum(C[i,j] for i,j in [(c[0],d[0]),(c[1],d[1])]))
            print("pairing B",[(c[0],d[1]),(c[1],d[0])],
                  sum(C[i,j] for i,j in [(c[0],d[1]),(c[1],d[0])]))
