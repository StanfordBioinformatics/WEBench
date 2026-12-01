# WHY: Measure spatial symmetry and luminance structure of convolutional weight products only.
import numpy as np
Z=np.load("/work/source_weights.npz")
def product(D,K,stride=1,dilation=1,groups=1):
    n,o,h,w=D.shape; oo,ig,kh,kw=K.shape
    ni=ig*groups; og=o//groups
    ans=np.zeros((n,ni,stride*(h-1)+dilation*(kh-1)+1,
                  stride*(w-1)+dilation*(kw-1)+1))
    for gy in range(kh):
        for gx in range(kw):
            for gr in range(groups):
                p=np.einsum("oi,noyx->niyx",K[gr*og:(gr+1)*og,:,gy,gx],
                            D[:,gr*og:(gr+1)*og],optimize=True)
                ans[:,gr*ig:(gr+1)*ig,
                    gy*dilation:gy*dilation+stride*(h-1)+1:stride,
                    gx*dilation:gx*dilation+stride*(w-1)+1:stride]+=p
    return ans
D=np.eye(128)[:,:,None,None]
D=product(D,Z["conv6_w"]); D=product(D,Z["conv5_w"])
R=product(D,Z["conv4_w"],groups=4); R[:,:,1:-1,1:-1]+=D
D=np.repeat(np.repeat(R,2,axis=2),2,axis=3)/4
D=product(D,Z["conv3_w"],dilation=2)
D=product(D,Z["conv2_w"],stride=2)
D=product(D,Z["conv1_w"],stride=2)
H=np.einsum("ij,jcyx->icyx",Z["fc1_w"],D,optimize=True)
lum=H.sum(axis=1)/np.sqrt(3); el=(lum*lum).sum(axis=(1,2))
ratio=el/(H*H).sum(axis=(1,2))
sym=(lum*lum[:,:,::-1]).sum(axis=(1,2))/el
y,x=np.mgrid[:95,:93]; y=y-47; x=x-46
varx=((lum*lum)*x*x).sum(axis=(1,2))/el
vary=((lum*lum)*y*y).sum(axis=(1,2))/el
central=((lum*lum)*((abs(x)<16)&(abs(y)<16))).sum(axis=(1,2))/el
d=Z["fc2_w"][1]-Z["fc2_w"][0]
print("row: output difference, luminance fraction, bilateral symmetry, width/height, central energy")
for i in sorted(np.where(d>.15)[0],key=lambda i:-(ratio[i]*(1+sym[i]))):
    print(int(i),*np.round([d[i],ratio[i],sym[i],np.sqrt(varx[i]/vary[i]),central[i]],3))
print("Cat pathways (same measures)")
for i in sorted(np.where(d<-.15)[0],key=lambda i:-(ratio[i]*(1+sym[i]))):
    print(int(i),*np.round([d[i],ratio[i],sym[i],np.sqrt(varx[i]/vary[i]),central[i]],3))
np.savez("/work/all_kernel_metrics.npz",kernels=D,headkernels=H,ratio=ratio,sym=sym,varx=varx,vary=vary,central=central)
