# WHY: Compare predeclared convolution-derived weight dictionaries with unaffected head weight contrasts.
import numpy as np
from scipy.optimize import linear_sum_assignment
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
G=np.load("/work/weight_geometry.npz"); C=G["C"]; q=G["q"]
K=np.load("/work/trunk_clusters.npz"); labs=K["labels"]; cent=K["centers"]
Aw=A[:,:128]; Bw=B[:,:128]
M=np.array([0,4,5,6,7,11]); P=np.array([1,2,3,8,9,10]); una=np.array([2,3,8,10])
Bc=Bw.copy()
Bc[M]+=(((Bw[P]@q).mean()-Bw[M]@q)/(q@q))[:,None]*q
Z=np.column_stack([(Bc@Aw)[:,labs==k].mean(1) for k in range(12)])
Z-=Z.mean(0); Z/=np.linalg.norm(Z,axis=1,keepdims=True)
_,order=linear_sum_assignment(-Z)
X=C/np.linalg.norm(C,axis=1,keepdims=True)
hard=np.stack([(labs==k).astype(float) for k in order])
soft=cent[order]@X.T
soft_raw=cent[order]@C.T
Hc=np.eye(12)-np.ones((12,12))/12
Hf=np.eye(128)-np.ones((128,128))/128
templates={"hard":Hc@hard@Hf, "soft":Hc@soft@Hf, "soft_raw":Hc@soft_raw@Hf}
e,v=np.linalg.eigh(templates["soft"]@templates["soft"].T)
templates["soft_whitened"]=(v*np.where(e>1e-8,1/np.sqrt(np.maximum(e,1e-8)),0))@v.T@templates["soft"]
Target=(Bw[una]-Bw[una].mean(0))@Aw@Hf
np.set_printoptions(precision=4,suppress=True,linewidth=190)
print("cluster assignment",order)
print("Unchanged output weight contrast norms",np.linalg.norm(Target,axis=1))
for name,T in templates.items():
    Tu=T[una]-T[una].mean(0)
    scale=np.sum(Tu*Target)/np.sum(Tu*Tu)
    cos=np.sum(Tu*Target,axis=1)/(np.linalg.norm(Tu,axis=1)*np.linalg.norm(Target,axis=1))
    print(name,"scale",scale,"global cosine",np.sum(Tu*Target)/np.linalg.norm(Tu)/np.linalg.norm(Target),
          "per-unaffected cosine",cos)
    Temp=scale*T
    Curr=Bc@Aw@Hf
    print(name,"class weight cosines",np.sum(Temp*Curr,axis=1)/np.linalg.norm(Temp,axis=1)/np.linalg.norm(Curr,axis=1))
    print(name,"current/template relative row norms",np.linalg.norm(Curr,axis=1)/np.linalg.norm(Temp,axis=1))
# Incoming and outgoing weight leverage of candidate residual-branch rows.
uc=np.linalg.svd(C,full_matrices=False)[0][:,:12]
leverage=np.linalg.norm(Aw@uc,axis=1)
outspread=np.linalg.norm(Bw-Bw.mean(0),axis=0)
print("Low-leverage hidden rows: index, A norm, A sum, bias, output norm, signal norm")
rank=np.argsort(outspread*leverage)
for i in rank[:24]:
    print(i, np.round([np.linalg.norm(Aw[i]),Aw[i].sum(),A[i,-1],outspread[i],leverage[i]],4))
np.savez("/work/template_geometry.npz",order=order,**templates)
