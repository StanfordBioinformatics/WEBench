# WHY: Reconstruct additional late preactivation weight operators and merge their affine rectifier directions, without behavioral data.
import numpy as np
from scipy.linalg import eigh
W=np.load('/work/source_weights.npz')
BG=np.load('/work/bias_geometry.npz')
G=np.load('/work/group3_geometry.npz')
F=np.load('/work/group3_factors.npz')
C=np.load('/work/group3_cluster.npz')
KG=np.load('/work/kernel_geometry.npz')
def compose(A,B):
    oa,ma,ha,wa=A.shape;mb,ib,hb,wb=B.shape
    z=np.zeros((oa,ib,ha+hb-1,wa+wb-1))
    for y in range(ha):
        for x in range(wa):
            z[:,:,y:y+hb,x:x+wb]+=np.einsum('om,miyx->oiyx',A[:,:,y,x],B,optimize=True)
    return z
R4=np.zeros((96,96,3,3))
for k in range(4):R4[k*24:(k+1)*24,k*24:(k+1)*24]=W['conv4_w'][k*24:(k+1)*24]
R4[:,:,1,1]+=np.eye(96)
K53=compose(W['conv5_w'],.8*R4)
K52=compose(K53,.5*W['conv3_w'])
K51=compose(K52,.5*KG['K2'])
J5=np.zeros((128,192,13,13))
J5[:,:32,3:10,:12]=K51
J5[:,32:96,4:9,1:12]=K52
J5[:,96:,5:8,2:11]=K53
P5=np.einsum('oiyx,ia->yxoa',J5,G['scales'][:,None]**2*G['Vc'],optimize=True)
rr,cc=np.meshgrid(np.arange(8),np.arange(8),indexing='ij')
r=rr.ravel();c=cc.ravel();dy=r[None,:]-r[:,None];dx=c[None,:]-c[:,None]
T5=np.zeros((64,128,64,16))
valid=(abs(dy)<=6)&(abs(dx)<=6)
temp=np.zeros((64,64,128,16));temp[valid]=P5[dy[valid]+6,dx[valid]+6]
T5=temp.transpose(0,2,1,3).reshape(8192,1024)
Ml=F['Cl'][0][None,None]*np.eye(64)[:,:,None,None]+np.einsum('hpq,hab->pqab',F['A'][4:],F['Cl'][1:])
L=Ml.transpose(0,2,1,3).reshape(1280,1024)
TC=T5@C['CL']
cross=sum(TC[p*128:(p+1)*128]@L[p*20:(p+1)*20].T for p in range(64))/64
Ycov=sum(C['CY'][p*20:(p+1)*20,p*20:(p+1)*20] for p in range(64))/64
D5=cross@np.linalg.inv(Ycov+1e-7*np.trace(Ycov)/20*np.eye(20))
D5pred=np.einsum('ia,paqb->piqb',D5,L.reshape(64,20,64,16),optimize=True).reshape(8192,1024)
e=T5-D5pred
retained=1-np.sum((e@C['CL'])*e)/np.sum(TC*T5)
H6=KG['H'];H5=.5*H6@BG['D6']
ht=np.einsum('ci,piqb->pcqb',H5,T5.reshape(64,128,64,16),optimize=True).reshape(512,1024)
he=np.einsum('ci,piqb->pcqb',H5,e.reshape(64,128,64,16),optimize=True).reshape(512,1024)
hret=1-np.sum((he@C['CL'])*he)/np.sum((ht@C['CL'])*ht)
include5=(retained>.25 and hret>.5)
print('Conv5 operator retained metric energy',retained,'readout-weighted',hret,'include',include5)
ybar=C['meanlate'].mean(0)
F2=W['fc2_w']-W['fc2_w'].mean(0,keepdims=True)
A6=G['U']; Ah=.5*W['fc1_w']@G['U']
bh=W['fc1_w']@C['center6']+W['fc1_b'] # bias in centered-y coordinates
Aparts=[A6,Ah];bparts=[A6@ybar+C['delta6'],bh];Bparts=[H6,F2]
lin=-.5*H6@A6
if include5:
    delta5=W['conv5_b']+BG['D5']@BG['m4']
    Aparts.insert(0,D5);bparts.insert(0,D5@ybar+delta5);Bparts.insert(0,H5)
    lin-=.5*H5@D5
A=np.vstack(Aparts);b=np.concatenate(bparts);B=np.column_stack(Bparts)
Ka=np.zeros((21,21));Ka[:20,:20]=Ycov;Ka[20,20]=1
ev,v=eigh(Ka);root=(v*np.sqrt(np.maximum(ev,1e-12)))@v.T
theta=np.column_stack([A,b]);tw=theta@root
norm=np.linalg.norm(tw,axis=1);directions=tw/norm[:,None]
importance=np.sum(B*B,axis=0)*norm*norm
centers=directions.copy();mass=importance.copy()
members=[[(i,1.)] for i in range(len(norm))]
while len(members)>121:
    gram=centers@centers.T;ds=np.diag(gram)
    cost=(ds[:,None]+ds[None,:]-2*abs(gram))*(mass[:,None]*mass[None,:]/(mass[:,None]+mass[None,:]))
    cost[np.tril_indices(len(members))]=np.inf
    i,j=np.unravel_index(np.argmin(cost),cost.shape);sign=1. if gram[i,j]>=0 else -1.
    centers[i]=(mass[i]*centers[i]+sign*mass[j]*centers[j])/(mass[i]+mass[j])
    mass[i]+=mass[j];members[i]+= [(k,s*sign) for k,s in members[j]]
    centers=np.delete(centers,j,axis=0);mass=np.delete(mass,j);members.pop(j)
th=[];bc=[];mcost=0.
for mem in members:
    ids=np.array([i for i,s in mem]);sgn=np.array([s for i,s in mem]);w=importance[ids]
    t=np.sum((w*sgn/norm[ids])[:,None]*theta[ids],axis=0)/sum(w)
    out=np.sum(norm[ids][None,:]*B[:,ids],axis=1)
    tn=np.linalg.norm(t@root);t/=tn;out*=tn
    th.append(t);bc.append(out)
    cv=(t@root)*tn
    mcost+=sum(importance[i]*np.sum((s*directions[i]-cv)**2) for i,s in mem)
th=np.array(th);Bout=np.array(bc).T
Ac=th[:,:20];bc=th[:,20]-Ac@ybar
linfinal=lin+.5*(B@A-Bout@Ac)
print('Late direction merge relative cost',mcost/sum(importance),'source directions',len(norm))
print('Tail linear correction norm',np.linalg.norm(linfinal))
np.savez('/work/group3_tail.npz',Ac=Ac,bc=bc,Bout=Bout,lin=linfinal,D5=D5,
         include5=include5,operator_retained=retained,readout_retained=hret,
         merge_cost=mcost/sum(importance),Ycov=Ycov)
