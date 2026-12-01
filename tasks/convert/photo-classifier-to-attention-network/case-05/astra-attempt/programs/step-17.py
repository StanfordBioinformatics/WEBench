# WHY: Merge affine rectifier weight directions, preserve their linear component algebraically, and derive centering from weight Grams.
import numpy as np
from scipy.linalg import eigh
from scipy.special import ndtr
W=np.load('/work/source_weights.npz')
BG=np.load('/work/bias_geometry.npz')
JG=np.load('/work/joint_geometry.npz')
G=np.load('/work/group3_geometry.npz')
F=np.load('/work/group3_factors.npz')
raw=G['rawE']; co=JG['metric_coef']; colors=JG['colors']; lengths=JG['lengths']
rr,cc=np.meshgrid(np.arange(8),np.arange(8),indexing='ij')
r=rr.ravel();c=cc.ravel();ey=r;ex=c
Ec=np.einsum('icp,ck->ikp',raw.reshape(20,3,64),colors)
cache={}
for py in range(-7,8):
    for px in range(-7,8):
        dist=(8*py+ey[:,None]-ey[None,:])**2+(8*px+ex[:,None]-ex[None,:])**2
        C=np.zeros((20,20))
        for ci in range(3):
            for li,length in enumerate(lengths):
                w=co[ci*6+li]
                if w<1e-12:continue
                s=(dist==0).astype(float) if length==0 else np.exp(-dist/(2*length*length))
                C+=w*Ec[:,ci]@s@Ec[:,ci].T
        cache[(py,px)]=C
CU=np.empty((64,20,64,20))
for p in range(64):
    for q in range(64):CU[p,:,q,:]=cache[(int(r[p]-r[q]),int(c[p]-c[q]))]
CU=CU.reshape(1280,1280)
Me=F['Ce'][0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',F['A'][:4],F['Ce'][1:])
DU=np.zeros((64,43,64,20))
for p in range(64):DU[p,:20,p,:]=np.eye(20)
DU[:,20:]=Me.transpose(0,2,1,3)
DU=DU.reshape(2752,1280)
CUG=DU@CU@DU.T
Cu=sum(CUG[p*43:(p+1)*43,p*43:(p+1)*43] for p in range(64))/64
Apre=np.zeros((224,43));Apre[:64,:20]=G['Fdec'];Apre[64:,20:]=G['decode']
mu=np.repeat(BG['m0'],64)
bpre=np.r_[G['Fdec']@raw@mu+np.tile(W['conv1_b'],2),
           W['conv2_b']+BG['D2']@BG['m1'],
           W['conv3_b']+BG['D3']@BG['m2']]
B=np.column_stack([.5*G['Vc'][:32].T,.5*G['Vc'][:32].T,
                   G['Vc'][32:96].T,G['Vc'][96:].T])
Ka=np.zeros((44,44));Ka[:43,:43]=Cu;Ka[43,43]=1
ev,vec=eigh(Ka);root=(vec*np.sqrt(np.maximum(ev,1e-12)))@vec.T
theta=np.column_stack([Apre,bpre])
weighted_theta=theta@root
norm=np.linalg.norm(weighted_theta,axis=1)
directions=weighted_theta/norm[:,None]
importance=np.sum(B*B,axis=0)*norm*norm
centers=directions.copy(); mass=importance.copy()
members=[[(i,1.)] for i in range(224)]
while len(members)>128:
    gram=centers@centers.T
    ds=np.diag(gram)
    costs=(ds[:,None]+ds[None,:]-2*abs(gram))*(mass[:,None]*mass[None,:]/(mass[:,None]+mass[None,:]))
    costs[np.tril_indices(len(members))]=np.inf
    i,j=np.unravel_index(np.argmin(costs),costs.shape)
    sign=1. if gram[i,j]>=0 else -1.
    new=(mass[i]*centers[i]+sign*mass[j]*centers[j])/(mass[i]+mass[j])
    members[i]=members[i]+[(k,s*sign) for k,s in members[j]]
    centers[i]=new;mass[i]+=mass[j]
    centers=np.delete(centers,j,axis=0);mass=np.delete(mass,j);members.pop(j)
th=[];Bout=[];cost=0.
for mem in members:
    ids=np.array([i for i,s in mem]);sgn=np.array([s for i,s in mem])
    w=importance[ids]
    t=np.sum((w*sgn/norm[ids])[:,None]*theta[ids],axis=0)/sum(w)
    b=np.sum(norm[ids][None,:]*B[:,ids],axis=1)
    tn=np.linalg.norm(t@root)
    t/=tn;b*=tn
    th.append(t);Bout.append(b)
    center=(t@root)*tn
    cost+=sum(importance[i]*np.sum((s*directions[i]-center)**2) for i,s in mem)
th=np.array(th);Bout=np.array(Bout).T
Ac=th[:,:43];bc=th[:,43]
Lcorr=.5*(B@Apre-Bout@Ac)
lc=.5*(B@bpre-Bout@bc)
print('Relative direction-merge tensor cost',cost/sum(importance))
print('Cluster sizes',np.unique([len(m) for m in members],return_counts=True))
print('Linear correction norm',np.linalg.norm(Lcorr),'constant correction norm',np.linalg.norm(lc))
# Compute the first-group coefficient Gram after merging; this is not sampled evaluation.
Dh=np.einsum('ia,paqb->piqb',Ac,DU.reshape(64,43,64,20),optimize=True).reshape(8192,1280)
CG=Dh@CU@Dh.T
std=np.sqrt(np.maximum(np.diag(CG),1e-12))
means=np.tile(bc,64)
z=means/std
meanrelu=std*np.exp(-.5*z*z)/np.sqrt(2*np.pi)+means*ndtr(z)
firstcenter=lc+Bout@meanrelu.reshape(64,128).mean(0)
firstmeans=meanrelu.reshape(64,128)@Bout.T+lc-firstcenter
CG/=std[:,None];CG/=std[None,:];np.clip(CG,-1,1,out=CG)
even=np.sqrt(np.maximum(1-CG*CG,0))+CG*np.arcsin(CG)-1
even*=std[:,None];even*=std[None,:];even/=2*np.pi
del CG,Dh
tmp=np.einsum('piqj,ai->paqj',even.reshape(64,128,64,128),Bout,optimize=True)
Cnon=np.einsum('paqj,bj->paqb',tmp,Bout,optimize=True).reshape(1024,1024)
del even,tmp
select=np.zeros((16,43));select[:,20:36]=np.eye(16)
Lin=select+Lcorr+.5*Bout@Ac
Clin=np.einsum('ia,paqb,jb->piqj',Lin,CUG.reshape(64,43,64,43),Lin,optimize=True).reshape(1024,1024)
CL=Clin+Cnon
Ml=F['Cl'][0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',F['A'][4:],F['Cl'][1:])
L=Ml.transpose(0,2,1,3).reshape(1280,1024)
CY=L@CL@L.T
CYdiag=np.stack([CY[p*20:(p+1)*20,p*20:(p+1)*20] for p in range(64)])
std6=np.sqrt(np.maximum(np.einsum('ia,pab,ib->pi',G['U'],CYdiag,G['U'],optimize=True),1e-12))
meanlate=np.einsum('pqab,qb->pa',Ml,firstmeans,optimize=True)
delta6=W['conv6_b']+BG['D6']@BG['m5']
mean6=meanlate@G['U'].T+delta6
z6=mean6/std6
center6=(std6*np.exp(-.5*z6*z6)/np.sqrt(2*np.pi)+mean6*ndtr(z6)).mean(0)
print('Group-3 late norm proxy quantiles',np.quantile(std6,[0,.1,.5,.9,1]))
np.savez('/work/group3_cluster.npz',Ac=Ac,bc=bc,Bout=Bout,Lcorr=Lcorr,lc=lc,
         firstcenter=firstcenter,firstmeans=firstmeans,center6=center6,delta6=delta6,
         meanlate=meanlate,std6=std6,CL=CL,CY=CY,CU=CU,Cu=Cu)
