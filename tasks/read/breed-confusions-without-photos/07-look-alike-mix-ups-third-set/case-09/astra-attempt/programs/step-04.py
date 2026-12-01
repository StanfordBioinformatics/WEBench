# WHY: Compute weight-only class-to-filter paths and summarize their color and spatial structure.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
P=np.asarray(W["fc2_w"])@np.asarray(W["fc1_w"])
for l in (6,5):
    P=P@np.asarray(W[f"conv{l}_w"]).sum((2,3))
R=np.eye(96)
K=np.asarray(W["conv4_w"]).sum((2,3))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]+=K[g*24:(g+1)*24]
P=P@R
P=P@np.asarray(W["conv3_w"]).sum((2,3))
P=P@np.asarray(W["conv2_w"]).sum((2,3))
np.save("/work/class_filter_paths.npy",P)
K1=np.asarray(W["conv1_w"])
F=K1.sum((2,3))
for ids in ([0,1,3,4],[2,5,6,7]):
    C=P[ids]-P[ids].mean(0)
    C=C/np.linalg.norm(C,axis=1,keepdims=True)
    print("units",ids)
    print("normalized class-to-conv1 directions\n",C)
    print("DC RGB projections\n",C@F)
    lum=K1.mean(1)
    energy=np.sum(lum**2,axis=(1,2))
    print("luminance-energy projection",C@energy)
    print("color-filter norm projection",C@np.linalg.norm(F,axis=1))
print("First-layer luminance kernels")
for i in range(32):
    print(i, np.round(K1[i].mean(0),2))
