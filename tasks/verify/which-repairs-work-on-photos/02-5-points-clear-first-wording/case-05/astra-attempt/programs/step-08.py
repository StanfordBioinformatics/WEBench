# WHY: Compute a weight-only row-angle kernel and distances between head parameterizations, without evaluating any network input.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); b=np.load("/work/bases.npz")
A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
names=["src"]+[str(j) for j in range(10)]+["Bfull","Sfull","Qfull"]
H1=[A1]+[A1+d for d in D1]+[A1+1.6*b[n+"1"] for n in ["B","S","Q"]]
H2=[A2]+[A2+d for d in D2]+[A2+1.6*b[n+"2"] for n in ["B","S","Q"]]
# Class-common output rows are immaterial to classification.
H2=[a-a.mean(0) for a in H2]
def angle_kernel(X,Y):
    nx=np.linalg.norm(X,axis=1);ny=np.linalg.norm(Y,axis=1)
    prod=nx[:,None]*ny[None,:]
    c=np.clip(X@Y.T/np.maximum(prod,1e-30),-1,1)
    th=np.arccos(c)
    return prod*(np.sin(th)+(np.pi-th)*c)/(2*np.pi)
gram=np.zeros((len(names),len(names)))
for i in range(len(names)):
    for j in range(i+1):
        K=angle_kernel(H1[i],H1[j])
        a=H2[i][:,:128];bb=H2[j][:,:128]
        val=np.sum((a@K)*bb)
        # Keep the bias-coordinate part separate and add its weight-space inner product.
        val+=H2[i][:,-1]@H2[j][:,-1]
        gram[i,j]=gram[j,i]=val
norm=np.sqrt(np.diag(gram))
dist=np.sqrt(np.maximum(norm[:,None]**2+norm[None,:]**2-2*gram,0))
cos=gram/np.outer(norm,norm)
print("names",names)
print("kernel norms",norm)
print("kernel cosine matrix\n",cos)
print("distance to Bfull,Sfull,Qfull,source")
print(dist[:,[11,12,13,0]])
# Classwise distances to full-strength B, for the weaker B-family variants.
for cand in [3,5,7,8]:
    i=cand+1; j=11
    kaa=angle_kernel(H1[i],H1[i]);kbb=angle_kernel(H1[j],H1[j]);kab=angle_kernel(H1[i],H1[j])
    a=H2[i][:,:128];bb=H2[j][:,:128]
    dd=np.sum((a@kaa)*a,1)+np.sum((bb@kbb)*bb,1)-2*np.sum((a@kab)*bb,1)
    dd+=(H2[i][:,-1]-H2[j][:,-1])**2
    print("candidate",cand,"row distances to Bfull",np.sqrt(np.maximum(dd,0)))
