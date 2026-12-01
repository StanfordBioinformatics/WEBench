# WHY: Decompose the first-layer common-coordinate component along relabelling contrasts.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
a=A[:,:128]; b=B[:,:128]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Q=np.zeros((12,2))
Q[4,0]=1; Q[[5,9,11],0]=-1/3
Q[8,1]=1; Q[[2,7,10],1]=-1/3
F=b.T@Q
y=a.mean(1)
X=np.column_stack((np.ones(128),F))
c=np.linalg.lstsq(X,y,rcond=None)[0]
print("two-contrast regression coefficients",c)
print("variance explained",1-np.var(y-X@c)/np.var(y))
print("F std",F.std(0),"F means",F.mean(0))
print("contrast dot products with Amean",F.T@y)
print("contrast component row-shift quantiles",np.percentile(F@c[1:],[0,5,25,50,75,95,100]))
print("A right directions corresponding to relabel contrasts: quantiles and constant-coordinate alignment")
R=np.linalg.lstsq(np.column_stack((np.ones(128),F)),a,rcond=None)[0][1:]
for r in R:
 print("mean",r.mean(),"std",r.std(),"quantiles",np.percentile(r,[0,10,25,50,75,90,100]),"cos1",r.mean()/np.sqrt(np.mean(r*r)))
print("Means conditional on first-layer row-mean quintile")
for ii in np.array_split(np.argsort(y),5):
 print("n",len(ii),"Amean",y[ii].mean(),"Anorm",np.linalg.norm(a[ii],axis=1).mean(),
       "B means U/T/S",*[b[g][:,ii].mean() for g in [[0,1,3,6],[4,8],[2,5,7,9,10,11]]])
# Orthogonalize the two fault contrasts against unaffected-class contrasts.
N=np.zeros((12,4))
N[[0,1,3,6],range(4)]=1
N-=N.mean(0)
T=np.column_stack((np.ones(128),b.T@N))
Fp=F-T@np.linalg.lstsq(T,F,rcond=None)[0]
cp=np.linalg.lstsq(Fp,y,rcond=None)[0]
print("partial contrast coefficients",cp)
print("partial contrast removed RMS",np.std(Fp@cp))
print("F component singular values",np.linalg.svd(F,compute_uv=False))
print("row-mean total RMS",np.std(y))
print("right-side common direction relation to fc1 column means")
print(np.corrcoef(np.vstack((R,a.mean(0)))))
np.savez("/work/contrast_stats.npz",Q=Q,F=F,Fp=Fp,c=c,cp=cp,R=R)
