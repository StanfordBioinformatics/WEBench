# WHY: Compute kernel-norm projection losses and compose convolution weights algebraically, including padding path counts.
import numpy as np, sys
sys.path.insert(0,'/work')
from algebra import stencil,smooth_gram,valid_sum,project_kernel
z=np.load('/work/source_weights.npz'); a=np.load('/work/algebraic_parts.npz')
rgb=.8*np.ones((3,3))+.2*np.eye(3)
for layer,sp,dp,p,length,inc in [
    (1,stencil(3,5),stencil(3,3),a['p1'],1.4,3),
    (2,stencil(5,3),stencil(3,3),a['p2'],1.3,32)]:
    ws=z[f'conv{layer}_w'].reshape(z[f'conv{layer}_w'].shape[0],inc,-1)
    wt=p.reshape(p.shape[0],inc,-1)
    cc=rgb if layer==1 else np.diag(a['m1']**2)
    cs=smooth_gram(sp,sp,length); ct=smooth_gram(dp,dp,length)
    ns=np.einsum('oip,ij,pq,ojq->o',ws,cc,cs,ws,optimize=True)
    nt=np.einsum('oip,ij,pq,ojq->o',wt,cc,ct,wt,optimize=True)
    print('layer',layer,'projected norm fraction',np.round(np.percentile(np.sqrt(nt/ns),[0,25,50,75,100]),3))
k1=z['conv1_w'].sum((2,3))
sol=np.linalg.lstsq(np.c_[k1,-np.ones(32)],-z['conv1_b'],rcond=None)[0]
print('First-layer common-offset relation:',sol,'residual RMS',np.sqrt(np.mean((np.c_[k1,-np.ones(32)]@sol+z['conv1_b'])**2)))
# Full residual block kernel.
r4=np.zeros((96,96,3,3))
for g in range(4):
    r4[g*24:(g+1)*24,g*24:(g+1)*24]=z['conv4_w'][g*24:(g+1)*24]
r4[np.arange(96),np.arange(96),1,1]+=1.
# Composition of conv5 with residual conv4; .8 is the fixed residual rectifier slope.
k45=np.zeros((128,96,3,9))
def pathvalid(d5,d4,size=8):
    total=1.
    for u,v in zip(d5,d4):
        span=max(0,u,u+v)-min(0,u,u+v)
        total*=max(0,1-span/size)
    return total
for x5 in range(7):
    w5=z['conv5_w'][:,:,0,x5]
    for y4 in range(3):
        for x4 in range(3):
            coef=.8*pathvalid((0,x5-3),(y4-1,x4-1))
            k45[:,:,y4,x5+x4]+=coef*(w5@r4[:,:,y4,x4])
pos=stencil(3,9)
point=np.einsum('oip,p->oi',k45.reshape(128,96,-1),
                smooth_gram(np.zeros((1,2)),pos,1.4)[0])
cs=smooth_gram(pos,pos,1.4)
nfull=np.einsum('oip,i,pq,oiq->o',k45.reshape(128,96,-1),a['m3']**2,cs,
               k45.reshape(128,96,-1),optimize=True)
npoint=np.sum(point**2*a['m3'][None,:]**2,axis=1)
gain=np.clip(np.sqrt(nfull/np.maximum(npoint,1e-15)),1.,1.5)
print('45 pointwise norm fraction',np.percentile(np.sqrt(npoint/nfull),[0,25,50,75,100]))
print('45 norm compensation',np.percentile(gain,[0,25,50,75,100]))
np.savez('/work/late_operator.npz',k45=k45,point=point,gain=gain,r4=r4,input_offset=sol[:3])
