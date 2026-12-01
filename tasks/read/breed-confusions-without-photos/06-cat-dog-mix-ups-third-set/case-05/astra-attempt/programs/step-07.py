# WHY: Form local pseudoinverse filter visualizations from weight tensors only; no forward activations or outputs are computed.
import numpy as np
from scipy.linalg import solve
np.set_printoptions(precision=4,suppress=True,linewidth=140)
def back(D,K,inshape,stride=1,pad=(0,0),dilation=1,groups=1):
    n,cout,oh,ow=D.shape;ci=K.shape[1]*groups;ih,iw=inshape
    R=np.zeros((n,ci,ih,iw));count=np.zeros((ih,iw))
    for ky in range(K.shape[2]):
        ys=np.arange(oh)*stride+ky*dilation-pad[0]
        oy=np.flatnonzero((ys>=0)&(ys<ih));iy=ys[oy]
        for kx in range(K.shape[3]):
            xs=np.arange(ow)*stride+kx*dilation-pad[1]
            ox=np.flatnonzero((xs>=0)&(xs<iw));ix=xs[ox]
            if not len(oy) or not len(ox):continue
            count[iy[:,None],ix[None,:]]+=1
            for g in range(groups):
                os=slice(g*(cout//groups),(g+1)*(cout//groups))
                ins=slice(g*(ci//groups),(g+1)*(ci//groups))
                V=D[:,os][:,:,oy][:,:,:,ox]
                P=np.einsum("oi,nohw->nihw",K[os,:,ky,kx],V,optimize=True)
                R[:,ins,iy[:,None],ix[None,:]]+=P
    return R/np.maximum(count,1)[None,None]
def inverse_filter(K,alpha,groups=1):
    R=np.zeros_like(K);c=K.shape[0]//groups
    for g in range(groups):
        V=K[g*c:(g+1)*c].reshape(c,-1)
        G=V@V.T
        R[g*c:(g+1)*c]=solve(G+alpha*np.trace(G)/c*np.eye(c),V,assume_a="pos").reshape(K[g*c:(g+1)*c].shape)
    return R
saved={}
for alpha in [.03,.3,3.]:
    B=np.asarray(W["fc1_w"]);A=np.asarray(W["fc2_w"])
    G=B@B.T
    D=A@solve(G+alpha*np.trace(G)/128*np.eye(128),B,assume_a="pos")
    D=np.maximum(D,0)
    D=np.broadcast_to(D[:,:,None,None],(8,128,8,8)).copy()
    for i in [6,5,4,3,2,1]:
        K=np.array(W[f"conv{i}_w"])
        groups=4 if i==4 else 1
        if i==4:
            for o in range(96):K[o,o%24,1,1]+=1
        if i==3:D=np.repeat(np.repeat(D,2,axis=2),2,axis=3)/4
        shape={6:(8,8),5:(8,8),4:(8,8),3:(16,16),2:(32,32),1:(64,64)}[i]
        pads={6:(3,0),5:(0,3),4:(1,1),3:(2,2),2:(2,1),1:(1,2)}[i]
        K=inverse_filter(K,alpha,groups)
        D=back(D,K,shape,stride=2 if i<=2 else 1,pad=pads,dilation=2 if i==3 else 1,groups=groups)
        if i>1:D=np.maximum(D,0)
        D/=np.linalg.norm(D.reshape(8,-1),axis=1)[:,None,None,None]+1e-12
    saved[str(alpha)]=D
    Q=D.reshape(8,3,16,4,16,4).mean((3,5))
    C=Q-Q.mean(0)
    print("\nalpha",alpha)
    print("RGB means",Q.mean((2,3)))
    print("centered RGB means / centered RMS",C.mean((2,3))/(np.sqrt((C*C).mean((1,2,3)))[:,None]+1e-12))
    print("low-frequency norms",np.linalg.norm(Q.reshape(8,-1),axis=1))
    print("coarse spatial std",Q.std((2,3)))
np.savez("/work/inverse_filter_visualizations.npz",**saved)
