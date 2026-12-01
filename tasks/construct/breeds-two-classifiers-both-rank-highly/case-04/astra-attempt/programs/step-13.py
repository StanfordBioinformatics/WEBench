# WHY: Repair a weight-product reconstruction residual, without using examples, logits, or activations.
import numpy as np, sys
from scipy.linalg import cholesky
sys.path.insert(0,"/work")
from build_front import collapse_pool, spatial_metric
w=np.load("/work/source_weights.npz");a=np.load("/work/front_aux.npz")
c=np.load("/work/weight_centers.npz")
p=dict(np.load("/work/front.npz"))
A=w["t2_b3_w"];b=w["t2_b3_b"]
ms=c["t2_b2_center"];mo=c["t2_b3_center"];mn=a["m2"];Dprev=a["D2"];D=a["D3"]
_,delta,_=collapse_pool(A,False,np.diag(ms**2))
delta=np.minimum(delta,.7*mo)
b=b+A.sum((2,3))@(ms-Dprev@mn)+delta
A=np.einsum("oihw,ij->ojhw",A,Dprev);old=A.sum((2,3))
A,_,_=collapse_pool(A,False,np.diag(mn**2))
b=b+(old-A.sum((2,3)))@mn
pos=np.array([(i,j) for i in [-1,0,1] for j in [-1,0,1]])
L=np.kron(cholesky(np.diag(mn**2)+1e-8*np.eye(32),lower=True),
          cholesky(spatial_metric(pos,pos)+1e-5*np.eye(9),lower=True))
F=np.column_stack((A.reshape(96,-1)@L,b+A.sum((2,3))@mn))
G=np.column_stack((p["c3_w"].reshape(48,-1)@L,p["c3_b"]+p["c3_w"].sum((2,3))@mn))
B=w["t2_b4_w"].copy();B[np.arange(96),np.arange(96),1,1]+=1
fc=w["t2_fc_w"][:,:96]+3*w["t2_fc_w"][:,96:];fc-=fc.mean(0)
H=fc@B.sum((2,3));C=H@D
R=H@(F-D@G)
gram=C@C.T;lam=.1*np.trace(gram)/10
deltaG=C.T@np.linalg.solve(gram+lam*np.eye(10),R)
step=min(.5,.15*np.linalg.norm(G)/max(np.linalg.norm(deltaG),1e-12))
Gn=G+step*deltaG
print("repair step",step,"relative coefficient change",np.linalg.norm(Gn-G)/np.linalg.norm(G))
print("contracted tensor residual before/after",np.linalg.norm(R),np.linalg.norm(H@(F-D@Gn)))
p["c3_w"]=np.linalg.solve(L.T,Gn[:,:-1].T).T.reshape(48,32,3,3)
p["c3_b"]=Gn[:,-1]-p["c3_w"].sum((2,3))@mn
np.savez("/work/front_pre_repair.npz",**dict(np.load("/work/front.npz")))
np.savez("/work/front.npz",**p)
