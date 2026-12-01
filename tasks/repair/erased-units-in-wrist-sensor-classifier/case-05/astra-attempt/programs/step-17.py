# WHY: Test nonlinear completion from class-indexed weight-product dictionaries against hidden weight entries.
import numpy as np
from scipy.spatial.distance import cdist
D=np.load("/work/source_weights.npz"); B=D["W2"]; C=D["W3"]; E=D["W4"]
active=np.array([1,2,3,5,6,7,8,9,11,12])
masks=np.load("/work/dictionary_diagnostics.npz")["masks"]
dicts={"W3":C,"class":E@C,"positive":np.maximum(E,0)@C,
       "negative":np.minimum(E,0)@C,
       "centerpositive":np.maximum(E-E.mean(0),0)@C}
for temp in [.05,.1,.2,.4]:
    P=np.exp((E-E.max(1,keepdims=True))/temp);P/=P.sum(1,keepdims=True)
    dicts["soft"+str(temp)]=P@C
records=[]
for name,base in dicts.items():
 for signed in [False,True]:
  Q0=np.r_[base,-base] if signed else base
  for center in [False,True]:
   Q=Q0-Q0.mean(0) if center else Q0.copy()
   Q/=np.maximum(Q.std(0),1e-8)
   for mode in ["euclid","cosine"]:
    for beta in [.25,1,4,16]:
     err=den=0.; ps=[];ys=[]
     for test in masks:
      keep=np.setdiff1d(active,test); U=B[keep];mu=U.mean(1);sd=U.std(1)
      z=np.c_[np.ones(len(keep)),C[:,keep].mean(0)]
      cf=np.linalg.solve(z.T@z+np.diag([1e-8,1e-4]),z.T@mu)
      mt=np.c_[np.ones(len(test)),C[:,test].mean(0)]@cf
      X=(U.T-mu)/sd
      A=Q[:,keep];T=Q[:,test]
      if mode=="euclid":
       dist=cdist(X,A,"sqeuclidean")/len(keep)
       logits=-beta*dist
       lognorm=np.ones((320,1))
      else:
       an=np.linalg.norm(A,axis=1,keepdims=True)
       xn=np.linalg.norm(X,axis=1,keepdims=True)
       A=A/np.maximum(an,1e-8);T=T/np.maximum(an,1e-8)
       logits=beta*(X/np.maximum(xn,1e-8))@A.T
       lognorm=xn
      logits-=logits.max(1,keepdims=True)
      P=np.exp(logits);P/=P.sum(1,keepdims=True)
      pred=(P@T)*lognorm*sd.mean()+mt
      Y=B[test].T
      err+=np.sum((pred-Y)**2);den+=np.sum((Y-Y.mean(0))**2)
      ps.append(pred.ravel());ys.append(Y.ravel())
     records.append((1-err/den,name,signed,center,mode,beta,np.corrcoef(np.concatenate(ps),np.concatenate(ys))[0,1]))
print("best dictionary results")
for r in sorted(records,reverse=True)[:25]:print(r)
np.savez("/work/path_dictionary_tests.npz",records=np.array(records,dtype=str))
np.savez("/work/path_dictionaries.npz",**dicts)
