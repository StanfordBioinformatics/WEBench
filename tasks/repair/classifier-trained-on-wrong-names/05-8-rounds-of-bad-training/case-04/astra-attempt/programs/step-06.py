# WHY: Estimate weight-only correlations in subsets with weak common output drift; assess joint correction geometry.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W['fc1_w']; B=W['fc2_w']
s=[0,2,5]; l=[1,3,4,6,7,8,9,10,11]
a=A.mean(1); m=B.mean(0); q=B[s].mean(0); d=q-B[l].mean(0)
subsets={
'all':np.ones(128,dtype=bool),
'd<0':d<0, 'a<0':a<0, 'a<-0.01':a<-.01,
'weak_m':m>-.04, 'weak_m_and_a<0':(m>-.04)&(a<0),
'not_extreme_m':m>-.1, 'middle_a':(a>-.02)&(a<.02)}
for name,idx in subsets.items():
    print(name,"n",idx.sum(),"means a,d,q,m",np.mean(np.array([a,d,q,m])[:,idx],axis=1))
    for x,key in [(d,'d'),(q,'q')]:
        X=np.stack([np.ones(idx.sum()),x[idx]],1)
        coef=np.linalg.lstsq(X,a[idx],rcond=None)[0]
        print(" a on",key,"coef",coef,"resstd",np.std(a[idx]-X@coef))
# Partial out the common output-weight direction, preserving all class-specific coordinates.
X=np.stack([np.ones(128),m],1)
P=X@np.linalg.pinv(X)
ar=a-a@P; qr=q-q@P
va=ar@ar; vq=qr@qr; co=ar@qr
rho=co/np.sqrt(va*vq)
k=(1-np.sqrt(1-rho*rho))/rho
ka=k*np.sqrt(va/vq)
kq=k*np.sqrt(vq/va)
print("joint partial covariance",va,vq,co,"rho",rho)
print("symmetric reverse coefficients a-=ka*q, q-=kq*a",ka,kq)
print("full regression coefficients",co/vq,co/va)
for fraction in [0,.5,ka/(co/vq),.8,1]:
    ca=fraction*co/vq
    cq=(co-ca*vq)/(va-ca*co)
    ap=ar-ca*qr; qp=qr-cq*ar
    print("fraction",fraction,"ca,cq",ca,cq,"std a,q",ap.std(),qp.std(),"dot",ap@qp)
# Weight-only preservation references: unaffected within-suppressed contrasts.
C=np.load('/work/contrast_bases.npz')['C']
R=np.load('/work/contrast_bases.npz')['R']
print("within-suppressed contrast squared norms",np.sum((R@B)**2,axis=1))
print("global-status expected d norm from those contrasts",np.sqrt((4/9)*np.mean(np.sum((R@B)**2,axis=1))))
