# WHY: Cross-validate active-unit-only weight predictors, excluding initialization-dominated rows.
import numpy as np,time
from scipy.linalg import eigh
w=np.load("/work/source_weights.npz");geo=np.load("/work/weight_geometry.npz")
B,C=w["W2"],w["W3"]
keep=np.setdiff1d(np.arange(16),w["lost_units"].astype(int))
active=keep[np.linalg.norm(B[keep],axis=1)>1]
dat=np.load("/work/bias_spectral_cv.npz");F=dat["features"]
families=[(1,2),(1,2,3),(0,1,2),(1,2,5),(1,2,6),(1,2,9,10),(1,2,3,4),(8,11),(9,10),tuple(range(14))]
metrics=[np.eye(320),geo["H"]@geo["H"],geo["first_angularfull"],geo["first_angular_summary"]]
den=[np.einsum("ij,jk,ik->",B[active],M,B[active]) for M in metrics]
G=C.T@C;G/=np.mean(np.diag(G)[active])
records=[];start=time.time()
for basis in ["full","summary","descriptor"]:
 R=geo[{"full":"first_angularfull","summary":"first_angular_summary","descriptor":"K"}[basis]]
 ev,U=eigh(R);ev=np.maximum(ev,1e-8);BT=B@U
 for fam in [0,1,2,6,9]:
  cols=families[fam];X=F[:,cols]
  for strength in [0,1,10,100]:
   S=G+strength*(X@X.T/len(cols)+1)
   for power in [0,.5,1]:
    r=(ev/np.median(ev))**power
    for noise in [.01,.1,1,10,100]:
     P=[]
     for j in active:
      tr=active[active!=j]
      e,Q=eigh(S[np.ix_(tr,tr)])
      coeff=(S[j,tr]@Q)[:,None]/(e[:,None]+noise/r[None,:])
      P.append(np.sum(coeff*(Q.T@BT[tr]),axis=0)@U.T)
     P=np.array(P);E=P-B[active]
     scores=[np.einsum("ij,jk,ik->",E,M,E)/d for M,d in zip(metrics,den)]
     records.append((*scores,["full","summary","descriptor"].index(basis),fam,strength,power,noise))
records=np.array(records)
for m,label in enumerate(["raw","smooth","angular_full","angular_summary"]):
 print("BEST",label)
 print(records[np.argsort(records[:,m])[:10]])
print("seconds",time.time()-start)
np.savez("/work/active_spectral_cv.npz",records=records)
