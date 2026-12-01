# WHY: Cross-validate bias-aware weight kernels and spectral predictors using intact W2 rows.
import numpy as np,time,itertools
from scipy.linalg import eigh
w=np.load("/work/source_weights.npz");geo=np.load("/work/weight_geometry.npz")
B,C,c,D=w["W2"],w["W3"],w["b3"],w["W4"]
keep=np.setdiff1d(np.arange(16),w["lost_units"].astype(int))
active=keep[np.linalg.norm(B[keep],axis=1)>1]
cn=np.linalg.norm(C,axis=1);dn=np.linalg.norm(D,axis=0)
V=np.column_stack([np.ones(320),c,abs(c),c*c,c**3,cn,dn,dn*dn,
                   c*cn,c*dn,abs(c)*dn,abs(c)*cn,C.mean(1),D.mean(0)])
F=C.T@V
names=["sumC","Ctb3","Ct_absb3","Ct_b3sq","Ct_b3cube","Ct_Cnorm","Ct_Dnorm","Ct_Dnormsq",
       "Ct_b3Cnorm","Ct_b3Dnorm","Ct_absb3Dnorm","Ct_absb3Cnorm","Ct_Cmean","Ct_Dmean"]
F=(F-F[active].mean(0))/(F[active].std(0)+1e-12)
ev,U=eigh(geo["first_angularfull"])
ev=np.maximum(ev,1e-9); BT=B@U
metrics=[np.eye(320),geo["H"]@geo["H"],geo["first_angularfull"],geo["first_angular_summary"]]
den=[np.einsum("ij,jk,ik->",B[active],M,B[active]) for M in metrics]
G=C.T@C;G/=np.mean(np.diag(G)[active])
families=[(1,2),(1,2,3),(0,1,2),(1,2,5),(1,2,6),(1,2,9,10),(1,2,3,4),(8,11),(9,10),tuple(range(14))]
records=[];start=time.time()
for cols in families:
 X=F[:,cols]
 for strength in [.1,1,10,100]:
  for const in [0,1]:
   S=G+strength*(X@X.T/len(cols)+const)
   for power in [0,.5,1]:
    r=(ev/np.median(ev))**power
    for noise in [.01,.1,1,10,100]:
     P=[]
     for j in active:
      tr=keep[keep!=j]
      e,Q=eigh(S[np.ix_(tr,tr)])
      coeff=(S[j,tr]@Q)[:,None]/(e[:,None]+noise/r[None,:])
      P.append(np.sum(coeff*(Q.T@BT[tr]),axis=0)@U.T)
     P=np.array(P);E=P-B[active]
     scores=[np.einsum("ij,jk,ik->",E,M,E)/d for M,d in zip(metrics,den)]
     records.append((*scores,families.index(cols),strength,const,power,noise))
records=np.array(records)
for m,label in enumerate(["raw","smooth","angular_full","angular_summary"]):
 print("BEST",label)
 for idx in np.argsort(records[:,m])[:10]:
  rec=records[idx];print(rec,"features",[names[i] for i in families[int(rec[4])]])
print("seconds",time.time()-start)
np.savez("/work/bias_spectral_cv.npz",records=records,features=F,names=np.array(names),families=np.array([str(x) for x in families]))
