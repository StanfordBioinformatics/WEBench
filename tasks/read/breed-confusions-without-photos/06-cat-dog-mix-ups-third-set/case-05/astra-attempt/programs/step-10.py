# WHY: Compare color-direction contrasts using least-squares alignments between weight-derived class directions and first-layer filters.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
K=np.asarray(W["conv1_w"])
DC=K.sum((2,3))
G=DC.T@DC
e,V=np.linalg.eigh(G)
print("DC Gram eigenvalues",e,"\neigenvectors\n",V)
P=np.load("/work/channel_projections.npz")
for key in ["signed","centered","svd_flat","posback_centered","posback"]:
    D=P[key];D=D-D.mean(0)
    D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-12)
    # Coordinates of a least-squares alignment, not inferred activations.
    C=D@DC@np.linalg.inv(G)
    print("\n",key,"RGB alignment\n",C)
    print("luminance, red-blue, green-opponent\n",
          np.column_stack([C.sum(1)/np.sqrt(3),(C[:,0]-C[:,2])/np.sqrt(2),
                           (2*C[:,1]-C[:,0]-C[:,2])/np.sqrt(6)]))
    print("paired RGB differences [0-1,2-3,4-6,5-7]\n",C[[0,2,4,5]]-C[[1,3,6,7]])
# Project onto entire local filter bank and average its spatial coordinates.
F=K.reshape(32,-1)
U,s,V=np.linalg.svd(F,full_matrices=False)
for alpha in [.03,.3,3.]:
    Inv=(U*(s/(s*s+alpha*np.mean(s*s))))@V
    D=P["centered"];D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-12)
    C=(D@Inv).reshape(8,3,3,5).mean((2,3))
    print("full-filter alignment alpha",alpha,"\n",C)
