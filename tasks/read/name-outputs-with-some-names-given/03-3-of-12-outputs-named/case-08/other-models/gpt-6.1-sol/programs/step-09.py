# WHY: Decompose weight-direction profiles into independent color/texture components, using only weight-derived tensors.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
D=np.load("/work/spectral_descriptors.npz")["desc"]
# Avoid redundant yellow and high/low-frequency columns.
cols=[0,1,3,4,7]
B=np.column_stack([np.ones(32),D[:,cols]])
decoder=np.linalg.solve(B.T@B+0.1*np.diag([0,1,1,1,1,1]),B.T).T
print("Coefficient order: intercept, luminosity, red-blue, green, spatial-frequency, orientation")
for file in ["/work/reverse_channels.npz","/work/within_group.npz","/work/inverse_decompositions.npz"]:
    Z=np.load(file)
    print("\nFILE",file)
    for k in Z.files:
        if Z[k].shape!=(12,32): continue
        if "positive" in k and "doubleFalse" in k: continue
        if "square_doubleFalse" in k: continue
        C=Z[k]@decoder
        print(k)
        for inds in [[0,3,4],[1,2,7],[5,6,8],[9,10,11]]:
            print(inds,np.round(C[inds,1:],3).tolist())
# Projection onto actual first-layer DC filter span, rather than heuristic color axes.
Q=W["conv1_w"].sum((2,3))
Q=Q-Q.mean(0)
Q/=np.sqrt(np.sum(W["conv1_w"]**2,axis=(1,2,3)))[:,None]
Proj=np.linalg.pinv(Q.T).T
Z=np.load("/work/within_group.npz")
print("\nRGB span coefficients for main within-group rules:")
for k in ["signed_doubleFalse_clipFalse","signed_doubleFalse_clipTrue","signed_doubleTrue_clipTrue",
          "positive_doubleTrue_clipFalse","positive_square_doubleTrue_clipFalse"]:
    print(k,"\n",np.round(Z[k]@Proj,3))
print("attention negative channels:",[(i,round(float(x),3)) for i,x in enumerate(W["attn_q"]) if x<0])
