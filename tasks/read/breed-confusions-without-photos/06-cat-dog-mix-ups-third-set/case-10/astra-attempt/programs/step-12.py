# WHY: Compose convolution-weight kernels backward to retain spatial information lost by kernel sums.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def back(K,M,stride=1,dilation=1,groups=1):
    n,co,h,w=K.shape
    _,ci,kh,kw=M.shape
    ci*=groups
    up=np.zeros((n,co,(h-1)*stride+1,(w-1)*stride+1))
    up[:,:,::stride,::stride]=K
    oh=up.shape[2]+(kh-1)*dilation; ow=up.shape[3]+(kw-1)*dilation
    out=np.zeros((n,ci,oh,ow))
    for g in range(groups):
        oc=slice(g*co//groups,(g+1)*co//groups)
        ic=slice(g*ci//groups,(g+1)*ci//groups)
        V=up[:,oc].transpose(0,2,3,1)
        for y in range(kh):
            for x in range(kw):
                Q=(V@M[oc,:,y,x]).transpose(0,3,1,2)
                out[:,ic,y*dilation:y*dilation+up.shape[2],x*dilation:x*dilation+up.shape[3]]+=Q
    return out
D=(np.eye(8)-np.ones((8,8))/8)@W['fc2_w']@W['fc1_w']
results={}
for mode in ['linear','positive_coefficients']:
    K=D[:,:,None,None].copy()
    for l in [6,5,4,3,2,1]:
        if mode=='positive_coefficients': K=np.maximum(K,0)
        if l==3:
            # Fixed averaging kernel used only for this algebraic weight summary.
            P=np.ones((96,1,2,2))/4
            K=back(K,P,stride=2,groups=96)
        Q=back(K,np.asarray(W[f'conv{l}_w']),stride=2 if l in (1,2) else 1,dilation=2 if l==3 else 1,groups=4 if l==4 else 1)
        if l==4:
            Q[:,:,1:-1,1:-1]+=2*K
        K=Q
        K/=max(np.linalg.norm(K),1e-15)
    results[mode]=K
    print(mode,'shape',K.shape,'per-class RGB kernel totals\n',K.sum((2,3)))
    # Display low-frequency luminance structure as signed ASCII, not as a photo.
    sm=gaussian_filter(K.sum(1),sigma=(0,3,3))
    for u in range(8):
        small=zoom(sm[u],(17/sm.shape[1],17/sm.shape[2]),order=1)
        small/=max(np.max(np.abs(small)),1e-15)
        levels=' .,:;irsXA253hMHGS#9B&@'
        q=np.clip(((small+1)*.5*(len(levels)-1)).astype(int),0,len(levels)-1)
        print('unit',u,'signed luminance template (- to +)')
        print('\n'.join(''.join(levels[v] for v in row) for row in q))
np.savez('/work/spatial_weight_kernels.npz',**results)
