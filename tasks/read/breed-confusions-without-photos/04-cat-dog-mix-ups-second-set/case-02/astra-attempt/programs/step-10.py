# WHY: Describe early convolution kernels and weight-derived class contrasts without evaluating inputs.
import numpy as np
w=np.load("/work/weights_copy.npz")
B=np.load("/work/linear_conv1_directions.npy")
C=w["conv1_w"]
for i in [1,11,12,19,21,23,24,26,28,29]:
    print("\nfilter",i,"gray kernel\n",np.round(C[i].sum(0),2))
    print("RGB channel norms",np.round(np.linalg.norm(C[i].reshape(3,-1),axis=1),3))
for j,k in [(1,3),(3,5),(4,5),(0,2),(6,7)]:
    d=B[j]-B[k]
    print("\nweight contrast",j,"minus",k)
    print([(int(i),round(float(d[i]),2)) for i in np.argsort(np.abs(d))[::-1][:12]])
print("Saved pass keys",list(np.load("/work/pass_1.npz").keys()))
