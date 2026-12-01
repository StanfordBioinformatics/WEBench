# WHY: Characterize first-layer filters and pairwise reverse-weight contrasts using weights alone.
import numpy as np
W=dict(np.load("/work/weights_copy.npz"))
T=dict(np.load("/work/templates.npz"))
np.set_printoptions(precision=3,suppress=True,linewidth=160)
K=W["conv1_w"]
luma=K.sum(1)
dc=K.sum((2,3))
energy=(K*K).sum((1,2,3))
x=np.arange(5)-2;y=np.arange(3)-1
dx=(luma*x[None,None,:]).sum((1,2))
dy=(luma*y[None,:,None]).sum((1,2))
print("Filter: bias, energy, RGB DC, luma")
for i in range(32):
    print(i,"b",round(W["conv1_b"][i],3),"E",round(energy[i],3),"dc",dc[i],"moments",round(dx[i],3),round(dy[i],3))
    print(luma[i])
pairs=[(0,7),(1,5),(2,3),(4,6)]
for name in ["signed_center_coeff","positive_center_coeff","positive_uniform_coeff"]:
    C=T[name]
    C=C/np.linalg.norm(C,axis=1,keepdims=True)
    print("\n",name)
    for a,b in pairs:
        d=C[a]-C[b]
        order=np.argsort(abs(d))[::-1][:12]
        print(a,b,"largest contrast",[(int(i),round(d[i],3)) for i in order])
# Filter covariances of learned kernels, not responses to any image.
Q=K.reshape(32,-1)@K.reshape(32,-1).T
e,v=np.linalg.eigh(Q)
print("conv1 Gram spectrum",e)
print("top conv1 channel eigenvectors",v[:,-5:].T)
