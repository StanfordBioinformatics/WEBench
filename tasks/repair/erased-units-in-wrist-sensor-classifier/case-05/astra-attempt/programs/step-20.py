# WHY: Compare shared weight-profile and bias estimators using masked surviving parameters only.
import numpy as np
D=np.load("/work/source_weights.npz");B=D["W2"];C=D["W3"];b=D["b2"]
active=np.array([1,2,3,5,6,7,8,9,11,12])
masks=np.load("/work/dictionary_diagnostics.npz")["masks"]
Gs=np.load("/work/downstream_grams.npz")
K=np.load("/work/summary_weight_kernel.npz")["K"]
J=np.eye(320)-np.ones((320,320))/320
K=J@K@J
s,V=np.linalg.eigh(K);s=np.maximum(s,0)
S=V@np.diag(s/(s+1))@V.T+np.ones((320,320))/320
features=np.c_[C.mean(0),C.T@D["b3"],np.linalg.norm(C,axis=0)]
features=(features-features[active].mean(0))/features[active].std(0)
records=[]
for gn in ["raw","sign","denoise1"]:
 G0=Gs[gn]/np.mean(np.diag(Gs[gn])[active])
 for meanweight in [0,.1,1,10]:
  for biasweight in [0,.1,1]:
   G=G0+meanweight*np.outer(features[:,0],features[:,0])+biasweight*np.outer(features[:,1],features[:,1])
   for ridge in [.01,.1,1,10]:
    for smooth in [0,.5,1]:
     er=de=be=bd=0.;ps=[];ys=[]
     for test in masks:
      keep=np.setdiff1d(active,test);U=B[keep];mu=U.mean(0)
      g=G[np.ix_(keep,keep)]
      cross=G[np.ix_(test,keep)]
      # Center the unit kernel and retain a shared incoming weight profile.
      gc=g-g.mean(0)[None,:]-g.mean(1)[:,None]+g.mean()
      cc=cross-cross.mean(1)[:,None]-g.mean(0)[None,:]+g.mean()
      coef=cc@np.linalg.inv(gc+ridge*np.eye(len(keep)))
      P=coef@(U-mu)+mu
      P=(1-smooth)*P+smooth*P@S
      pb=coef@(b[keep]-b[keep].mean())+b[keep].mean()
      Y=B[test]
      er+=np.sum((P-Y)**2);de+=np.sum((Y-Y.mean(1,keepdims=True))**2)
      be+=np.sum((pb-b[test])**2);bd+=np.sum((b[test]-b[active].mean())**2)
      ps.append(P.ravel());ys.append(Y.ravel())
     records.append((1-er/de,1-be/bd,gn,meanweight,biasweight,ridge,smooth,
                     np.corrcoef(np.concatenate(ps),np.concatenate(ys))[0,1]))
print("best weight profiles")
for r in sorted(records,reverse=True)[:15]:print(r)
print("best bias prediction")
for r in sorted(records,key=lambda x:x[1],reverse=True)[::3][:10]:print(r)
np.savez("/work/profile_bias_tests.npz",records=np.array(records,dtype=str))
