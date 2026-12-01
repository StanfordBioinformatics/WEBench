# WHY: Form spatial backward weight tensors by transposed kernel multiplication. These are algebraic visualisations of weights, not activations from any input.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=2,suppress=True,linewidth=170)
D=np.load("/work/bias_scales.npz")
F=np.asarray(W["fc2_w"],float); F-=F.mean(0)
A=np.asarray(W["fc1_w"],float)
def transpose_kernel(R,T,insize,stride=1,padding=(0,0),dilation=1,groups=1):
    n,o,oh,ow=R.shape
    _,ic,kh,kw=T.shape
    Z=np.zeros((n,ic*groups,insize,insize))
    og=o//groups
    for y in range(kh):
        iy=np.arange(oh)*stride-padding[0]+y*dilation
        good_y=(iy>=0)&(iy<insize)
        sy=np.where(good_y)[0]; dy=iy[good_y]
        for x in range(kw):
            ix=np.arange(ow)*stride-padding[1]+x*dilation
            good_x=(ix>=0)&(ix<insize)
            sx=np.where(good_x)[0]; dx=ix[good_x]
            for g in range(groups):
                block=R[:,g*og:(g+1)*og][:,:,sy[:,None],sx[None,:]]
                v=np.einsum("nohw,oi->nihw",block,T[g*og:(g+1)*og,:,y,x],optimize=True)
                for a,yy in enumerate(dy):
                    Z[:,g*ic:(g+1)*ic,yy,dx]+=v[:,:,a,:]
    return Z

def prep(R,mu=None,center=False):
    if mu is not None: R=R*mu[None,:,None,None]
    if center: R=R-R.mean(0,keepdims=True)
    return np.maximum(R,0)/(np.linalg.norm(R)+1e-20)

results={}
for center in [False,True]:
    G=np.maximum(F,0)@A
    R=np.zeros((12,128,8,8))
    R[:,:,3:5,3:5]=G[:,:,None,None]/4
    R=prep(R,center=center)
    R=transpose_kernel(R,np.asarray(W["conv6_w"]),8,padding=(3,0))
    R=prep(R,D["mu5"],center)
    R=transpose_kernel(R,np.asarray(W["conv5_w"]),8,padding=(0,3))
    R=prep(R,D["mu4"],center)
    R=R+transpose_kernel(R,np.asarray(W["conv4_w"]),8,padding=(1,1),groups=4)
    R=prep(R,D["mu3"],center)
    R=np.repeat(np.repeat(R,2,axis=2),2,axis=3)/4
    R=transpose_kernel(R,np.asarray(W["conv3_w"]),16,padding=(2,2),dilation=2)
    R=prep(R,D["mu2"],center)
    R=transpose_kernel(R,np.asarray(W["conv2_w"]),32,stride=2,padding=(2,1))
    R=prep(R,D["mu1"],center)
    T=transpose_kernel(R,np.asarray(W["conv1_w"]),64,stride=2,padding=(1,2))
    results[str(center)]=T
    low=gaussian_filter(T,sigma=(0,0,3,3)).reshape(12,3,8,8,8,8).mean((3,5))
    print("\nCENTERED",center)
    for u in range(12):
        L=low[u].mean(0); C=low[u,0]-low[u,2]
        print("unit",u,"colour sums",np.round(low[u].sum((1,2))/max(np.linalg.norm(low[u]),1e-20),2),
              "centre RGB",np.round(low[u,:,2:6,2:6].sum((1,2))/max(np.linalg.norm(low[u]),1e-20),2))
        if center:
            print("luminance | red-blue (each relative to its own maximum absolute value)")
            chars=" .:-=+*#%@"
            z1=np.clip((L/(np.max(np.abs(L))+1e-20)+1)*4.5,0,9).astype(int)
            z2=np.clip((C/(np.max(np.abs(C))+1e-20)+1)*4.5,0,9).astype(int)
            for row1,row2 in zip(z1,z2):
                print("".join(chars[v] for v in row1)+" | "+"".join(chars[v] for v in row2))
np.savez("/work/spatial_weight_tensors.npz",**results)
