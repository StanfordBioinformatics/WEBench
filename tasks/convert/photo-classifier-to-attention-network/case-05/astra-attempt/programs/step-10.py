# WHY: Compute a deterministic, weight-derived centering proxy from coefficient Gram matrices, without input samples.
import numpy as np
from scipy.special import ndtr
W=np.load('/work/source_weights.npz')
G=np.load('/work/bias_geometry.npz')
JG=np.load('/work/joint_geometry.npz')
F=np.load('/work/two_stage_factors.npz')
raw=F['rawE']; colors=JG['colors']; lengths=JG['lengths']; co=JG['metric_coef']
rr,cc=np.meshgrid(np.arange(8),np.arange(8),indexing='ij')
r=rr.ravel(); c=cc.ravel()
dy=r[:,None]-r[None,:]; dx=c[:,None]-c[None,:]
ey,ex=rr.ravel(),cc.ravel()
Ec=np.einsum('icp,ck->ikp',raw.reshape(27,3,64),colors)
cache={}
for py in range(-7,8):
    for px in range(-7,8):
        d2=(8*py+ey[:,None]-ey[None,:])**2+(8*px+ex[:,None]-ex[None,:])**2
        C=np.zeros((27,27))
        for ci in range(3):
            for li,length in enumerate(lengths):
                weight=co[ci*6+li]
                if weight<1e-12: continue
                S=(d2==0).astype(float) if length==0 else np.exp(-d2/(2*length*length))
                C+=weight*(Ec[:,ci]@S@Ec[:,ci].T)
        cache[(py,px)]=C
CU=np.empty((64,27,64,27))
for p in range(64):
    for q in range(64): CU[p,:,q,:]=cache[(int(dy[p,q]),int(dx[p,q]))]
CU=CU.reshape(1728,1728)
CU=.5*(CU+CU.T)
print('Raw coefficient metric symmetry residual',np.max(abs(CU-CU.T)))
Ae=F['A'][:4]
Me=F['Ce'][0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',Ae,F['Ce'][1:])
De=-2*np.einsum('ia,pqab->piqb',F['decode2'],Me,optimize=True)
D=np.zeros((64,128,64,27))
for p in range(64): D[p,:64,p,:]=F['Fdec']
D[:,64:]=De
D=D.reshape(8192,1728)
CD=D@CU@D.T
std=np.sqrt(np.maximum(np.diag(CD),1e-12))
mu=np.tile(G['m0'],64) if False else np.repeat(G['m0'],64)
delta1=F['Fdec']@raw@mu+np.tile(W['conv1_b'],2)
delta2=W['conv2_b']+G['D2']@G['m1']
rmean=-.5*(F['Vc'][32:].T@delta2)
delta2proj=-2*F['decode2']@rmean
means=np.tile(np.r_[delta1,delta2proj],64)
z=means/std
rect_center=std*np.exp(-.5*z*z)/np.sqrt(2*np.pi)+means*ndtr(z)
B=np.column_stack([.5*F['Vc'][:32].T,.5*F['Vc'][:32].T,F['Vc'][32:].T])
first_means=rect_center.reshape(64,128)@B.T+rmean
first_center=first_means.mean(0)
# Even-part coefficient Gram: covariance of the centered half-absolute-value component.
CD/=std[:,None]; CD/=std[None,:]
np.clip(CD,-1,1,out=CD)
even=np.sqrt(np.maximum(1-CD*CD,0))
even+=CD*np.arcsin(CD)
even-=1
even*=std[:,None]; even*=std[None,:]; even/=2*np.pi
del CD,D,De
tmp=np.einsum('piqj,ai->paqj',even.reshape(64,128,64,128),B,optimize=True)
Cnonlin=np.einsum('paqj,bj->paqb',tmp,B,optimize=True).reshape(1024,1024)
del even,tmp
Dlin=.25*F['Vc'][:32].T@(F['Fdec'][:32]+F['Fdec'][32:])
Clin=np.einsum('ia,paqb,jb->piqj',Dlin,CU.reshape(64,27,64,27),Dlin,optimize=True).reshape(1024,1024)
CL=Cnonlin+Clin
Ml=F['Cl'][0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',F['A'][4:],F['Cl'][1:])
L=Ml.transpose(0,2,1,3).reshape(1280,1024)
CY=L@CL@L.T
CYdiag=np.stack([CY[p*20:(p+1)*20,p*20:(p+1)*20] for p in range(64)])
var6=np.einsum('ia,pab,ib->pi',F['U'],CYdiag,F['U'],optimize=True)
std6=np.sqrt(np.maximum(var6,1e-12))
meanlate=np.einsum('pqab,qb->pa',Ml,first_means-first_center,optimize=True)
delta6=W['conv6_b']+G['D6']@G['m5']
mean6=meanlate@F['U'].T+delta6
zz=mean6/std6
center6=(std6*np.exp(-.5*zz*zz)/np.sqrt(2*np.pi)+mean6*ndtr(zz)).mean(0)
print('First rectifier scale proxy quantiles',np.quantile(std.reshape(64,128)[:,:64],[0,.1,.5,.9,1]))
print('Second rectifier scale proxy quantiles',np.quantile(std.reshape(64,128)[:,64:],[0,.1,.5,.9,1]))
print('Late rectifier scale proxy quantiles',np.quantile(std6,[0,.1,.5,.9,1]))
print('Late centering proxy quantiles',np.quantile(center6,[0,.1,.5,.9,1]))
np.savez('/work/centering_proxy.npz',first_center=first_center,center6=center6,delta6=delta6,
         rmean=rmean,delta1=delta1,delta2proj=delta2proj,std6=std6,mean6=mean6,
         CL=CL,CY=CY,CU=CU,first_means=first_means)
