# WHY: Build the three-rectifier early-group operators and compressed coefficient spaces solely from source tensors.
import numpy as np
from scipy.linalg import svd,eigh
W=np.load('/work/source_weights.npz')
G=np.load('/work/bias_geometry.npz')
JG=np.load('/work/joint_geometry.npz')
KG=np.load('/work/kernel_geometry.npz')
def compose(A,B):
    oa,ma,ha,wa=A.shape; mb,ib,hb,wb=B.shape
    C=np.zeros((oa,ib,ha+hb-1,wa+wb-1))
    for y in range(ha):
        for x in range(wa):
            C[:,:,y:y+hb,x:x+wb]+=np.einsum('om,miyx->oiyx',A[:,:,y,x],B,optimize=True)
    return C
R4=np.zeros((96,96,3,3))
for g in range(4): R4[g*24:(g+1)*24,g*24:(g+1)*24]=W['conv4_w'][g*24:(g+1)*24]
R4[:,:,1,1]+=np.eye(96)
Tail3=compose(W['conv6_w'],compose(.5*W['conv5_w'],.8*R4))
J=np.zeros((128,192,13,13))
J[:,:32,:,:12]=KG['K']
J[:,32:96,1:12,1:12]=JG['Ktail']
J[:,96:,2:11,2:11]=Tail3
L2=np.zeros((64,192,5,5)); L2[:,:,1:4,1:4]=JG['L2']
L3=compose(.5*W['conv3_w'],JG['L2'])
# Norm of the physical conv3 linearized filter under the weight-derived stationary metric.
L3full=np.zeros((96,3,31,29))
for y in range(3):
    for x in range(3):
        L3full[:,:,8*y:8*y+15,8*x:8*x+13]+=.5*np.einsum('oi,icyx->ocyx',W['conv3_w'][:,:,y,x],JG['L2full'],optimize=True)
colors=JG['colors']; co=JG['metric_coef']; lengths=JG['lengths']
yy,xx=np.meshgrid(np.arange(31),np.arange(29),indexing='ij')
pos=np.column_stack([yy.ravel(),xx.ravel()])
dist=np.sum((pos[:,None]-pos[None,:])**2,axis=2)
var3=np.zeros(96)
for ci in range(3):
    f=np.einsum('ocp,c->op',L3full.reshape(96,3,-1),colors[:,ci])
    for li,length in enumerate(lengths):
        if co[ci*6+li]<1e-12: continue
        S=np.eye(len(pos)) if length==0 else np.exp(-dist/(2*length*length))
        var3+=co[ci*6+li]*np.einsum('op,pq,oq->o',f,S,f,optimize=True)
std3=np.sqrt(np.maximum(var3,1e-12))
sc=np.r_[G['m1']*np.sqrt(np.pi-1),JG['linstd']*.5*np.sqrt(1-2/np.pi),std3*.5*np.sqrt(1-2/np.pi)]
Js=J*sc[None,:,None,None]
U,su,_=svd(Js.reshape(128,-1),full_matrices=False); U=U[:,:20]
V,sv,_=svd(Js.transpose(1,0,2,3).reshape(192,-1),full_matrices=False); V=V[:,:16]
Vc=V/sc[:,None]
print('Group-3 retained channel energies',sum(su[:20]**2)/sum(su**2),sum(sv[:16]**2)/sum(sv**2))
F1=np.load('/work/two_stage_factors.npz')['F']
ev,vec=eigh(JG['Cpatch']); ev=np.maximum(ev,ev.max()*1e-8)
Rt=(vec*np.sqrt(ev))@vec.T; Ri=(vec/np.sqrt(ev))@vec.T
forced=-.5*(np.einsum('ia,ijyx->ajyx',Vc[32:96],L2,optimize=True)+
             np.einsum('ia,ijyx->ajyx',Vc[96:],L3,optimize=True))
allL=np.concatenate([L2,L3])
weights=np.linalg.norm(Vc[32:],axis=1)
a=F1@Rt
b=forced.transpose(0,2,3,1).reshape(-1,192)@Rt
c=(allL*weights[:,None,None,None]).transpose(0,2,3,1).reshape(-1,192)@Rt
joined=np.vstack([a/np.linalg.norm(a),b/np.linalg.norm(b),.5*c/np.linalg.norm(c)])
_,sr,vr=svd(joined,full_matrices=False); Vr=vr[:20].T
rawE=Vr.T@Ri; Fdec=F1@Rt@Vr
Lcoef=np.einsum('ojyx,jk->okyx',allL,Rt@Vr,optimize=True)
rcoef=np.einsum('ojyx,jk->okyx',forced,Rt@Vr,optimize=True)
print('Group-3 raw metric retained energy',sum(sr[:20]**2)/sum(sr**2))
# Coefficient metric on a 5x5 patch neighborhood.
ey,ex=np.meshgrid(np.arange(8),np.arange(8),indexing='ij'); ey=ey.ravel(); ex=ex.ravel()
Ec=np.einsum('icp,ck->ikp',rawE.reshape(20,3,64),colors)
cache={}
for py in range(-4,5):
    for px in range(-4,5):
        d2=(8*py+ey[:,None]-ey[None,:])**2+(8*px+ex[:,None]-ex[None,:])**2
        m=np.zeros((20,20))
        for ci in range(3):
            for li,length in enumerate(lengths):
                w=co[ci*6+li]
                if w<1e-12: continue
                S=(d2==0).astype(float) if length==0 else np.exp(-d2/(2*length*length))
                m+=w*Ec[:,ci]@S@Ec[:,ci].T
        cache[(py,px)]=m
pr,pc=np.meshgrid(np.arange(5),np.arange(5),indexing='ij'); pr=pr.ravel(); pc=pc.ravel()
CM=np.empty((25,20,25,20))
for p in range(25):
    for q in range(25): CM[p,:,q,:]=cache[(int(pr[p]-pr[q]),int(pc[p]-pc[q]))]
CM=CM.reshape(500,500)
LF=Lcoef.transpose(0,2,3,1).reshape(160,500)
RF=rcoef.transpose(0,2,3,1).reshape(16,500)
dec0=(LF@CM@RF.T)@np.linalg.inv(RF@CM@RF.T+1e-8*np.eye(16))
res=LF-dec0@RF
weighted=weights[:,None]*res
u,se,_=svd(weighted@CM@weighted.T,full_matrices=False)
extra=u[:,:7].T@weighted/np.sqrt(np.maximum(se[:7,None],1e-12))
RFall=np.vstack([RF,extra])
decode=(LF@CM@RFall.T)@np.linalg.inv(RFall@CM@RFall.T+1e-8*np.eye(23))
err=LF-decode@RFall
print('Group-3 preactivation decode weighted error',
      np.sqrt(np.sum((err@CM)*err)/np.sum((LF@CM)*LF)))
early=RFall.reshape(23,5,5,20).transpose(0,3,1,2)
late=np.einsum('oa,oiyx,ib->yxab',U,Js,V,optimize=True)
np.savez('/work/group3_geometry.npz',U=U,Vc=Vc,rawE=rawE,Fdec=Fdec,F=F1,
         decode=decode,early=early,late=late,scales=sc,std3=std3,
         Lcoef=Lcoef,weights=weights)
print('Third-layer linear norm proxy',np.quantile(std3,[0,.1,.5,.9,1]))
