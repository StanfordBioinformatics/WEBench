# WHY: Compare algebraic class-path definitions and conv4 directional gains; no inputs or activations.
import numpy as np
z=np.load('/work/weights.npz'); s=np.load('/work/centering.npz')
K=s['K']; b=z['conv4_b']; F=z['fc2_w']; H=z['fc1_w']
def ks(a):
    kh,kw=a.shape[2:]
    return np.einsum('oihw,h,w->oi',a,1-np.abs(np.arange(kh)-kh//2)/8,1-np.abs(np.arange(kw)-kw//2)/8)
V=ks(z['conv6_w']); U=ks(z['conv5_w'])
def leaky(a,t): return np.maximum(a,0)+t*np.minimum(a,0)
Ds={}
Ds['signed']=(F-F.mean(0))@H@V@U
Ds['Fpositive']=np.maximum(F,0)@H@V@U
Ds['Fcpositive']=np.maximum(F-F.mean(0),0)@H@V@U
for t in [0,.25,.5,.75]:
    Ds['positive_paths_'+str(t)]=leaky(leaky(leaky(F-F.mean(0),t)@H,t)@V,t)@U
for name,D in Ds.items():
    D=D-D.mean(0)
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    print('\n',name)
    for m in [.5,.6,.7,.8]:
        r=b+m*K.sum(1)
        scores=D@r
        print("m",m,np.round(scores,2),"bottom",np.argsort(scores)[:5])
    gain=np.einsum('ij,ij->i',D@K,D)
    print("selfgain",np.round(gain,2),"bottom",np.argsort(gain)[:5])
    offmean=D@K.sum(1)
    print("alignment centered residual at m=.6",np.round(D@(b+.6*K.sum(1)-np.mean(b+.6*K.sum(1))),2))
np.savez('/work/directions.npz',**Ds)
