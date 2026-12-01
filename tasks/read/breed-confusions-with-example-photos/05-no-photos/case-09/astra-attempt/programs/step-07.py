# WHY: Form output-associated spatial weight templates by transposed weight operations only.
import numpy as np
from scipy.ndimage import gaussian_filter
z=np.load('/work/weights_copy.npz')
def adjoint(D,K,shape,stride=1,pad=(0,0),dil=1,groups=1):
    n,co,ho,wo=D.shape
    ci=K.shape[1]*groups
    R=np.zeros((n,ci,*shape))
    cog=co//groups; cig=ci//groups
    for y in range(K.shape[2]):
        for x in range(K.shape[3]):
            iy=np.arange(ho)*stride+y*dil-pad[0]
            ix=np.arange(wo)*stride+x*dil-pad[1]
            ay=np.where((iy>=0)&(iy<shape[0]))[0]
            ax=np.where((ix>=0)&(ix<shape[1]))[0]
            if not len(ay) or not len(ax): continue
            for g in range(groups):
                block=D[:,g*cog:(g+1)*cog][:,:,ay[:,None],ax]
                V=np.einsum('nohw,oi->nihw',block,K[g*cog:(g+1)*cog,:,y,x],optimize=True)
                for a,yy in enumerate(iy[ay]):
                    R[:,g*cig:(g+1)*cig,yy,ix[ax]]+=V[:,:,a,:]
    return R
F=z['fc2_w']-z['fc2_w'].mean(0)
allT={}
for seed in ['center','uniform']:
    P=np.maximum(np.maximum(F,0)@z['fc1_w'],0)
    yy,xx=np.mgrid[:8,:8]
    mask=np.exp(-((yy-3.5)**2+(xx-3.5)**2)/2) if seed=='center' else np.ones((8,8))
    D=P[:,:,None,None]*mask
    for i,shape,stride,pad,dil,groups in [
        (6,(8,8),1,(3,0),1,1),(5,(8,8),1,(0,3),1,1),
        (4,(8,8),1,(1,1),1,4)]:
        R=adjoint(D,z[f'conv{i}_w'],shape,stride,pad,dil,groups)
        D=np.maximum(R+D if i==4 else R,0)
    # Fixed equal distribution across the four pool positions, not a data-derived max-pool mask.
    D=np.repeat(np.repeat(D,2,axis=2),2,axis=3)/4
    for i,shape,stride,pad,dil in [(3,(16,16),1,(2,2),2),(2,(32,32),2,(2,1),1)]:
        D=np.maximum(adjoint(D,z[f'conv{i}_w'],shape,stride,pad,dil),0)
    T=adjoint(D,z['conv1_w'],(64,64),2,(1,2))
    T/=np.linalg.norm(T.reshape(8,-1),axis=1)[:,None,None,None]
    allT[seed]=T
    print("\nTEMPLATE",seed)
    print("RGB integrals",np.round(T.sum((2,3)),3))
    for j in range(8):
        L=gaussian_filter(T[j].mean(0),2)
        small=L.reshape(8,8,8,8).mean((1,3))
        small/=np.max(np.abs(small))+1e-12
        print("unit",j,"luminance template x10\n",np.rint(10*small).astype(int))
np.savez('/work/spatial_weight_templates.npz',**allT)
