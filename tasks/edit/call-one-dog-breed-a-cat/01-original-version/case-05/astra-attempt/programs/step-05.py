# WHY: Form convolution-kernel products to compare spatial and colour structure of weight directions.
import numpy as np
Z=np.load("/work/source_weights.npz")
names=["head63","head106","head23","head18","feature95","feature62"]
D=np.stack([Z["fc1_w"][63],Z["fc1_w"][106],Z["fc1_w"][23],Z["fc1_w"][18],
            np.eye(128)[95],np.eye(128)[62]])[:,:,None,None]
def product(D,K,stride=1,dilation=1,groups=1):
    n,o,h,w=D.shape
    oo,ig,kh,kw=K.shape
    assert oo==o
    ni=ig*groups; og=o//groups
    ans=np.zeros((n,ni,stride*(h-1)+dilation*(kh-1)+1,
                  stride*(w-1)+dilation*(kw-1)+1))
    for gy in range(kh):
        for gx in range(kw):
            for gr in range(groups):
                p=np.einsum("oi,noyx->niyx",
                            K[gr*og:(gr+1)*og,:,gy,gx],
                            D[:,gr*og:(gr+1)*og],optimize=True)
                ans[:,gr*ig:(gr+1)*ig,
                    gy*dilation:gy*dilation+stride*(h-1)+1:stride,
                    gx*dilation:gx*dilation+stride*(w-1)+1:stride]+=p
    return ans
D=product(D,Z["conv6_w"])
D=product(D,Z["conv5_w"])
R=product(D,Z["conv4_w"],groups=4)
R[:,:,1:-1,1:-1]+=D
# Equal weighting of pool locations defines a fixed linear weight product, not actual max pooling.
D=np.repeat(np.repeat(R,2,axis=2),2,axis=3)/4
D=product(D,Z["conv3_w"],dilation=2)
D=product(D,Z["conv2_w"],stride=2)
D=product(D,Z["conv1_w"],stride=2)
print("kernel shape",D.shape)
np.savez("/work/linear_kernel_products.npz",kernels=D,names=np.array(names))
chars=" .:-=+*#%@"
for n,T in zip(names,D):
    lum=T.sum(axis=0)/np.sqrt(3)
    energy=(T*T).sum()
    low=np.pad(lum,((0,1),(0,3))).reshape(24,4,24,4).mean(axis=(1,3))
    low=low/(np.max(np.abs(low))+1e-12)
    print(n,"luminance energy fraction",round(float((lum*lum).sum()/energy),4),
          "DC RGB",np.round(T.sum(axis=(1,2)),3).tolist())
    for row in low:
        print("".join(chars[int(np.clip((v+1)*4.5,0,9))] for v in row))
