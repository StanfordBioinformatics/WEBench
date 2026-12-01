# WHY: Use least squares between weight-derived directions and the filter color basis.
import numpy as np
A=np.load("/work/weights_copy.npz")
K=A["conv1_w"]; R=K.sum((2,3))
print("color Gram",np.round(R.T@R,3))
print("color Gram eigensystem",np.linalg.eigh(R.T@R))
Dfile=np.load("/work/weight_contractions.npz")
for name in ["signed_plain","signed_double_center","positive_double_center","signed_ridge0.1","signed_ridge1","signed_ridge10"]:
    D=Dfile[name]
    print("\n",name)
    for q in [[0,3,5,6],[1,2,4,7]]:
        Q=D[q]-D[q].mean(0)
        for ridge in [0,.1,1]:
            C=Q@R@np.linalg.inv(R.T@R+ridge*np.trace(R.T@R)/3*np.eye(3))
            C/=np.linalg.norm(C,axis=1,keepdims=True)
            print(q,"ridge",ridge,"RGB",np.round(C,3))
