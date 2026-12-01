# WHY: Check spatial weight-kernel statistics under fixed algebraic variants; no network execution or response fitting.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=3,suppress=True,linewidth=200)
def tr(C,V,size,stride=1,pad=(0,0),dil=1,groups=1):
    N,O,OH,OW=C.shape; _,IG,KH,KW=V.shape; IH,IW=size
    R=np.zeros((N,IG*groups,IH,IW)); OG=O//groups
    for ky in range(KH):
        yi=np.arange(OH)*stride+ky*dil-pad[0]; sy=np.flatnonzero((yi>=0)&(yi<IH)); dy=yi[sy]
        for kx in range(KW):
            xi=np.arange(OW)*stride+kx*dil-pad[1]; sx=np.flatnonzero((xi>=0)&(xi<IW)); dx=xi[sx]
            for g in range(groups):
                q=C[:,g*OG:(g+1)*OG][:,:,sy[:,None],sx[None,:]]
                p=np.einsum("nohw,oi->nihw",q,V[g*OG:(g+1)*OG,:,ky,kx],optimize=True)
                R[:,g*IG:(g+1)*IG,dy[:,None],dx[None,:]]+=p
    return R
F=np.array(W["fc2_w"],copy=True); F-=F.mean(0)
B=F@W["fc1_w"]
results={}
for strength,residual,center in ((0,.25,False),(0,1,False),(.25,.5,False),(.5,.5,False),(0,.5,True)):
    name=f"b{strength}_r{residual}_c{center}"
    def weight(i):
        V=np.array(W[f"conv{i}_w"],copy=True)
        if center and i!=4:
            V-=V.mean(axis=0,keepdims=True)
        return V
    def scaling(C,i):
        b=np.asarray(W[f"conv{i}_b"])
        return C*(1+np.tanh(strength*b/max(b.std(),1e-9)))[None,:,None,None]
    C=np.zeros((12,128,8,8)); C[:,:,3:5,3:5]=B[:,:,None,None]/4
    C=tr(scaling(C,6),weight(6),(8,8),pad=(3,0))
    C=tr(scaling(C,5),weight(5),(8,8),pad=(0,3))
    C=scaling(C,4)
    C=C+residual*tr(C,weight(4),(8,8),pad=(1,1),groups=4)
    C=np.repeat(np.repeat(C,2,2),2,3)/4
    C=tr(scaling(C,3),weight(3),(16,16),pad=(2,2),dil=2)
    C=tr(scaling(C,2),weight(2),(32,32),stride=2,pad=(2,1))
    C=tr(scaling(C,1),W["conv1_w"],(64,64),stride=2,pad=(1,2))
    results[name]=C
    # Statistics of kernel entries in broad spatial bands, not evaluations on input images.
    sm=gaussian_filter(C,sigma=(0,0,3,3))
    middle=sm[:,:,16:48,16:48].mean((2,3))
    outer=(sm.sum((2,3))-sm[:,:,16:48,16:48].sum((2,3)))/(64*64-32*32)
    upper=sm[:,:,16:32,16:48].mean((2,3))
    lower=sm[:,:,32:48,16:48].mean((2,3))
    D=np.column_stack([middle.sum(1), outer.sum(1),middle[:,0]-middle[:,2],upper.sum(1),lower.sum(1)])
    D/=np.maximum(D.std(0),1e-12)
    print(name,"columns central brightness, outer brightness, central red-blue, upper brightness, lower brightness:\n",D)
np.savez("/work/spatial_variants.npz",**results)
