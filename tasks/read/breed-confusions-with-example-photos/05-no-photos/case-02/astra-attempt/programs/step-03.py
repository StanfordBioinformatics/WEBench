# WHY: Analyze output-label relationships and signed weight paths to first-layer filters, without using any image or activation.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=150)
cats=[0,3,5,6]; dogs=[1,2,4,7]
H=np.asarray(W["fc2_w"],float)
for group in [cats,dogs]:
    V=H[group]-H[group].mean(0)
    C=V@V.T
    print("group",group,"cosine\n",C/np.sqrt(np.outer(np.diag(C),np.diag(C))))
    print("distances\n",np.sqrt(np.maximum(0,np.diag(C)[:,None]+np.diag(C)[None,:]-2*C)))
# Collapse each convolution's spatial axes, retaining channel connections.
M={i:np.asarray(W[f"conv{i}_w"],float).sum(axis=(2,3)) for i in range(1,7)}
R=np.eye(96)
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]+=M[4][g*24:(g+1)*24]
T=H@W["fc1_w"]
path={}
path[6]=T.copy()
for i in [6,5]:
    T=T@M[i];path[i-1]=T.copy()
T=T@R;path[3]=T.copy()
T=T@M[3];path[2]=T.copy()
T=T@M[2];path[1]=T.copy()
print("Raw signed path to RGB:\n",T@M[1])
for group in [cats,dogs]:
    A=T[group]-T[group].mean(0)
    print("Group",group,"centered conv1 path top +/-:")
    for j,row in zip(group,A):
        print(j,"+",[(int(k),round(row[k],3)) for k in np.argsort(row)[-6:][::-1]],
              "-",[(int(k),round(row[k],3)) for k in np.argsort(row)[:6]])
print("Conv1 RGB DC filter weights, bias, spatial variation")
for k in range(32):
    a=np.asarray(W["conv1_w"][k])
    print(k,np.round(a.sum((1,2)),3),"bias",round(float(W["conv1_b"][k]),3),
          "variation",round(float(np.linalg.norm(a-a.mean((1,2),keepdims=True))),3))
np.savez("/work/paths.npz",**{f"p{k}":v for k,v in path.items()},rgb=T@M[1])
