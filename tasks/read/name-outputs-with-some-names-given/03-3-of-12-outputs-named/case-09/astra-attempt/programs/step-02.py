# WHY: Compare algebraic projections of output weight rows through the weight tensors,
# and describe first-layer filters. These are weight products, not input evaluations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.load("/work/static_weights.npz")
F=A["fc2_w"]-A["fc2_w"].mean(0)
mats={}
for i in (1,2,3,5,6):
    mats[i]=A[f"conv{i}_w"].sum((2,3))
m4=np.eye(96)
for g in range(4):
    m4[g*24:(g+1)*24,g*24:(g+1)*24]+=A["conv4_w"][g*24:(g+1)*24].sum((2,3))
mats[4]=m4
def cos(x):
    x=x-x.mean(0)
    return x@x.T/np.maximum(np.outer(np.linalg.norm(x,axis=1),np.linalg.norm(x,axis=1)),1e-12)
D=F@A["fc1_w"]
saved={"head_to_g":D}
for level in [6,5,4,3,2,1]:
    print("at layer",level,"cosine\n",cos(D))
    print("row norms",np.linalg.norm(D,axis=1))
    saved[f"at{level}"]=D
    D=D@mats[level]
print("signed full weight product RGB:\n",D)
K=A["conv1_w"]
print("conv1 filter summaries: i, bias, RGB sums, RGB norm, DC/total, y/x derivative")
for i,k in enumerate(K):
    rgb=k.sum((1,2))
    yy=np.arange(3)[:,None]-1
    xx=np.arange(5)[None,:]-2
    print(i,round(A["conv1_b"][i],3), np.round(rgb,3), 
          np.round(np.linalg.norm(k.reshape(3,-1),axis=1),3),
          round(np.linalg.norm(rgb)/np.sqrt(15)/np.linalg.norm(k),3),
          np.round([(k*yy).sum(),(k*xx).sum()],3))
np.savez("/work/projections.npz",**saved)
