# WHY: Compute weight-path signatures and interpretable first-layer filter statistics.
import numpy as np
A=np.load("/work/weights_copy.npz")
K=A["conv1_w"]
dc=K.sum((2,3))
energy=np.linalg.norm(K.reshape(32,-1),axis=1)
spatial=np.sqrt(np.sum((K-K.mean((2,3),keepdims=True))**2,axis=(1,2,3)))
print("conv1: channel, RGB sums, DC luminance, spatial-energy/total-energy, bias")
for i in range(32):
    print(i, np.round(dc[i],3),round(float(dc[i].sum()),3),
          round(float(spatial[i]/energy[i]),3),round(float(A["conv1_b"][i]),3))

B={}
for l in [2,3,5,6]:
    B[l]=A[f"conv{l}_w"].sum((2,3))
B[4]=np.zeros((96,96))
for g in range(4):
    B[4][g*24:(g+1)*24,g*24:(g+1)*24]=A["conv4_w"][g*24:(g+1)*24].sum((2,3))
B[4]+=np.eye(96)
D=A["fc2_w"]-A["fc2_w"].mean(axis=0)
variants={}
for norm in [False,True]:
    for rect in [False,True]:
        R=D.copy()
        for M in [A["fc1_w"], B[6],B[5],B[4],B[3],B[2]]:
            if rect:
                R=np.maximum(R,0)
            if norm:
                M=M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-12)
            R=R@M
        variants[f"norm{norm}_rect{rect}"]=R
        color=R@dc
        print("\n",f"norm{norm}_rect{rect}")
        print("weight-path RGB sums\n",np.round(color,3))
        print("luminance ranking",np.argsort(color.sum(1)).tolist())
        for u in range(12):
            print("u",u,"top conv1",np.argsort(R[u])[-6:][::-1].tolist(),
                  "bottom",np.argsort(R[u])[:4].tolist())
np.savez("/work/path_signatures.npz",**variants,dc=dc)
