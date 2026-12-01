# WHY: Build multiscale weight-cosine constraints and optimize replacement rows in the span of the supplied filters.
import numpy as np,pickle,time
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz"); A=z["W1"];b=z["b1"];B=z["W2"];C=z["W3"]-z["W3"].mean(axis=0,keepdims=True)
bad=np.array([0,5,6]); good=np.array([1,2,3,4,7,8,9,10,11])
F=(C@(np.maximum(B,0)+2*np.minimum(B,0))).T
K=F@F.T/np.outer(np.linalg.norm(F,axis=1),np.linalg.norm(F,axis=1))
yy,xx=np.indices((28,28)); metrics=[];ii,jj=np.triu_indices(9,1)
for sy,sx in [(0,0),(.5,.5),(1,1),(0,2),(2,0),(2,2)]:
 for radius in [6,10,1000]:
  for centered in [False,True]:
   mask=np.exp(-((yy-13.5)**2+(xx-13.5)**2)/(2*radius**2))
   X=(gaussian_filter(A.reshape(12,28,28),(0,sy,sx))*mask).reshape(12,-1)
   if centered:X-=X.mean(axis=1,keepdims=True)
   G=X@X.T
   G/=np.mean(np.diag(G))
   Gn=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
   kv=K[np.ix_(good,good)][ii,jj];gv=Gn[np.ix_(good,good)][ii,jj]
   slope,offset=np.linalg.lstsq(np.stack([kv,np.ones_like(kv)],axis=1),gv,rcond=None)[0]
   cor=np.corrcoef(kv,gv)[0,1]
   if cor>.2 and slope>0:
    metrics.append(dict(G=G,target=slope*K+offset,weight=cor**2,
                        config=(sy,sx,radius,centered),cor=cor,slope=slope,offset=offset))
sw=sum(m["weight"] for m in metrics)
for m in metrics:m["weight"]/=sw
print("retained metrics",len(metrics),"correlation range",min(m["cor"] for m in metrics),max(m["cor"] for m in metrics))
# Orthonormal coordinates prevent ill-conditioning from the filter basis.
U,s,V=np.linalg.svd(A,full_matrices=False)
P=np.diag(1/s)@U.T
theta0=A[bad]@V.T
theta0/=np.linalg.norm(theta0,axis=1,keepdims=True)
rawGG=A@A.T
for m in metrics:m["H"]=P@m["G"]@P.T
pairs=[(i,j) for i in range(3) for j in range(i+1,3)]
def objective(flat,prior):
 T=flat.reshape(3,12)
 n=np.linalg.norm(T,axis=1)
 loss=0.;grad=np.zeros_like(T)
 for m in metrics:
  H=m["H"]; w=m["weight"]
  TG=T@P@m["G"][:,good]
  q=np.einsum("ik,ik->i",T@H,T)
  den=np.sqrt(np.maximum(q,1e-15))[:,None]*np.sqrt(np.diag(m["G"])[good])[None,:]
  pred=TG/den; e=pred-m["target"][np.ix_(bad,good)]
  loss+=w*np.mean(e**2)
  Jbase=P@m["G"][:,good]
  for i in range(3):
   jac=Jbase/den[i][None,:]-(H@T[i])[:,None]*pred[i][None,:]/q[i]
   grad[i]+=2*w/27*(jac@e[i])
  for i,j in pairs:
   hTi=H@T[i];hTj=H@T[j]
   pij=float(T[i]@hTj/np.sqrt(q[i]*q[j]))
   ee=pij-m["target"][bad[i],bad[j]]
   wp=w/27
   loss+=wp*ee**2
   grad[i]+=2*wp*ee*(hTj/np.sqrt(q[i]*q[j])-pij*hTi/q[i])
   grad[j]+=2*wp*ee*(hTi/np.sqrt(q[i]*q[j])-pij*hTj/q[j])
 cos=np.sum(T*theta0,axis=1)/n
 loss+=prior*np.mean(1-cos)
 grad+=prior/3*(-theta0/n[:,None]+cos[:,None]*T/n[:,None]**2)
 return loss,grad.ravel()
scale=np.load("/work/final_scale_design.npz")["predicted_norms"]
mask=np.zeros(12);mask[bad]=1
candidates=[]
for prior in [0,.005,.02,.05]:
 starts=[theta0.copy()]
 base=np.load("/work/gram_sigma1.npz")["W1"][bad]@V.T
 starts.append(base/np.linalg.norm(base,axis=1,keepdims=True))
 best=None
 for st in starts:
  fit=minimize(lambda t:objective(t,prior),st.ravel(),jac=True,method="L-BFGS-B",options={"maxiter":1200,"ftol":1e-13,"gtol":1e-9})
  if best is None or fit.fun<best.fun:best=fit
 T=best.x.reshape(3,12);T=T/np.linalg.norm(T,axis=1,keepdims=True)*scale[:,None]
 coef=T@P
 Ar=A.copy();br=b.copy();Ar[bad]=coef@A;br[bad]=coef@b
 name=f"/work/multimetric_prior{prior}.npz"
 np.savez(name,corrupt_mask=mask,W1=Ar,b1=br)
 print("prior",prior,"loss",best.fun,"success",best.success,"file",name)
 print("coefficients",np.round(coef,3))
 print("means",Ar[bad].mean(axis=1),"biases",br[bad])
 print("donor cos",np.sum(Ar[bad]*A[bad],axis=1)/scale/np.linalg.norm(A[bad],axis=1))
 candidates.append((prior,name,best.fun,coef))
with open("/work/multimetric_design.pkl","wb") as f:
 pickle.dump(dict(metrics=metrics,candidates=candidates,P=P,V=V,K=K),f)
