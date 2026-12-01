# WHY: Compute products and decompositions of weights, without evaluating any input.
import numpy as np
W=np.load("/work/weights_copy.npz")
names=["Abyssinian","Beagle","Boxer","Egyptian Mau","English Cocker Spaniel","Great Pyrenees","Japanese Chin","Maine Coon","Persian","Pug","Ragdoll","Russian Blue","Siamese","Sphynx","Wheaten Terrier","Yorkshire Terrier"]
K={i:W[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)}
K4=np.zeros((96,96))
for g in range(4): K4[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
C=W["fc2_w"]-W["fc2_w"].mean(axis=0)
F=C@W["fc1_w"]
A=W["conv3_w"].reshape(96,-1)
U,S,V=np.linalg.svd(A,full_matrices=False)
print("conv3 top singular values",np.round(S[:24],3))
print("conv3 bias",np.round(W["conv3_b"],3))
print("head norm, head-product norm")
for j in range(16):
    print(j,names[j],round(np.linalg.norm(C[j]),3),round(np.linalg.norm(F[j]),3))
for r in [0.,.25,.5,1.]:
    D=F@K[6]@K[5]@(np.eye(96)+r*K4)
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    # These are coefficient contractions, not activations on an input.
    metrics=np.array([D@W["conv3_b"],
                      D@A.mean(axis=1),
                      D@np.linalg.norm(A,axis=1),
                      np.linalg.norm(D@A,axis=1),
                      D@U[:,0]*S[0],
                      D@U[:,1]*S[1],
                      D@U[:,2]*S[2]]).T
    print("\nresidual factor",r,"columns: bias, mean, rownorm, projected norm, PCs1-3")
    for j in range(16): print(j,np.round(metrics[j],4))
np.savez("/work/weight_diagnostics.npz",C=C,F=F,K4=K4,U=U,S=S,V=V)
