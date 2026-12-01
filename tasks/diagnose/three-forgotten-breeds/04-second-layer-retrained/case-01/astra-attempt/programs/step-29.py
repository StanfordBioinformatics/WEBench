# WHY: Compare norms of spatial transposed weight products; these are weight-derived directions, not activations evaluated on inputs.
import numpy as np
w=np.load('/work/weights.npz')
def tr(z,k,hw,stride=1,pad=(0,0),dil=1,groups=1):
    B,O,H,Q=z.shape; _,ii,kh,kw=k.shape
    out=np.zeros((B,ii*groups,*hw)); og=O//groups
    for g in range(groups):
        for a in range(kh):
            iy=np.arange(H)*stride-pad[0]+a*dil; vy=(iy>=0)&(iy<hw[0])
            for b in range(kw):
                ix=np.arange(Q)*stride-pad[1]+b*dil; vx=(ix>=0)&(ix<hw[1])
                t=np.einsum('bohw,oi->bihw',z[:,g*og:(g+1)*og],k[g*og:(g+1)*og,:,a,b],optimize=True)
                out[:,g*ii:(g+1)*ii,iy[vy,None],ix[None,vx]]+=t[:,:,vy][:,:,:,vx]
    return out
C=w['fc2_w']-w['fc2_w'].mean(0)
Y,X=np.mgrid[:8,:8]
res=[]
for placement,sp in [('uniform',np.ones((8,8))),('center',np.exp(-((Y-3.5)**2+(X-3.5)**2)/5))]:
    for lam in [0,.25,.5,.75,1.]:
        q=(C*((1-lam)+lam*(C>0)))@w['fc1_w']
        proto=np.maximum(np.maximum(C,0)@w['fc1_w'],0)
        q=q[:,:,None,None]*sp;proto=proto[:,:,None,None]*sp
        for i,pad in [(6,(3,0)),(5,(0,3))]:
            q=tr(q*((1-lam)+lam*(proto>0)),w[f'conv{i}_w'],(8,8),pad=pad)
            proto=np.maximum(tr(proto,w[f'conv{i}_w'],(8,8),pad=pad),0)
        q*=((1-lam)+lam*(proto>0))
        q=q+tr(q,w['conv4_w'],(8,8),pad=(1,1),groups=4)
        proto=np.maximum(proto+tr(proto,w['conv4_w'],(8,8),pad=(1,1),groups=4),0)
        q=np.repeat(np.repeat(q,2,2),2,3)/4
        proto=np.repeat(np.repeat(proto,2,2),2,3)/4
        q=tr(q*((1-lam)+lam*(proto>0)),w['conv3_w'],(16,16),pad=(2,2),dil=2)
        q/=np.sqrt(np.sum(q*q,axis=(1,2,3),keepdims=True))
        out=tr(q,w['conv2_w'],(32,32),stride=2,pad=(2,1))
        gain=np.sqrt(np.sum(out*out,axis=(1,2,3)))
        # Blockwise norm ignores spatial overlap, serving as another fixed reference.
        A=w['conv2_w'].reshape(64,-1)
        G=A@A.T
        block=np.sqrt(np.einsum('bihw,ij,bjhw->b',q,G,q,optimize=True))
        res.append(np.r_[placement=='center',lam,gain,block])
        print(placement,lam,'gain',np.round(gain,3),'weakest',np.argsort(gain)[:6])
res=np.array(res)
np.save('/work/spatial_gain_diagnostics.npy',res)
for label,v in [('spatial',res[:,2:18]),('local',res[:,18:])]:
    print(label,'standardized mean',np.round(((v-v.mean(1,keepdims=True))/v.std(1,keepdims=True)).mean(0),3))
