# WHY: Contract downstream weights with spatial-overlap coefficients and class-derived adjoint directions.
# These are weight products, not forward activations for any input.
import numpy as np
z=np.load('/work/weights.npz')
def overlap(k,n=8):
    return 1-np.abs(np.arange(k)-(k//2))/n
for l,n in [(4,8),(5,8),(6,8)]:
    w=z[f'conv{l}_w']; y=overlap(w.shape[2],n); x=overlap(w.shape[3],n)
    K=np.einsum('oiyx,y,x->oi',w,y,x)
    s=K.sum(1); b=z[f'conv{l}_b']
    print('layer',l,'overlap-corrected bias/sum corr',np.corrcoef(s,b)[0,1],
          'balance slope',-s@b/(s@s))
def adjoint(T,w):
    # Linear transpose of a convolutional weight operator on weight-derived directions.
    nj,no,h,ww=T.shape
    ni=w.shape[1]; kh,kw=w.shape[2:]
    R=np.zeros((nj,ni,h,ww))
    for ky in range(kh):
        dy=ky-kh//2
        oy0=max(0,-dy); oy1=min(h,h-dy)
        for kx in range(kw):
            dx=kx-kw//2
            ox0=max(0,-dx); ox1=min(ww,ww-dx)
            R[:,:,oy0+dy:oy1+dy,ox0+dx:ox1+dx] += np.einsum(
                'johw,oi->jihw',T[:,:,oy0:oy1,ox0:ox1],w[:,:,ky,kx],optimize=True)
    return R
A=z['fc2_w']-z['fc2_w'].mean(0)
B=z['fc1_w']; w4=z['conv4_w']
paths={}
for start in ['signed','positive']:
    a=A if start=='signed' else np.maximum(A,0)
    for mode in ['linear','guided','guided4']:
        q=a@B
        if mode!='linear': q=np.maximum(q,0)
        q=np.broadcast_to(q[:,:,None,None]/64,(16,128,8,8)).copy()
        q=adjoint(q,z['conv6_w'])
        if mode!='linear': q=np.maximum(q,0)
        q=adjoint(q,z['conv5_w'])
        if mode=='guided4': q=np.maximum(q,0)
        paths[start+'_'+mode]=q
for name,Q in paths.items():
    Q=Q-Q.mean(0)
    norm=np.linalg.norm(Q.reshape(16,-1),axis=1)*8
    pb=Q.sum((2,3))@z['conv4_b']
    ps=np.zeros(16)
    quad=np.zeros(16)
    for g in range(4):
        sl=slice(24*g,24*(g+1))
        R=adjoint(Q[:,sl],w4[sl])
        ps+=R.sum((1,2,3))
        quad+=np.sum(R*Q[:,sl],axis=(1,2,3))
    print('\n',name)
    for mu in [.3,.4,.5,.6]:
        sc=(pb+mu*ps)/norm
        print('balance',mu,np.round(sc,3),'lowest',np.argsort(sc)[:5])
    print('residual quadratic',np.round(quad/(norm/8)**2,3))
np.savez('/work/spatial_directions.npz',**paths)
