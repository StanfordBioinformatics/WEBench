# WHY: Compose convolution kernels and compare their spectral descriptors along class weight paths.
# These tensors are filters formed from weights, not network evaluations.
import numpy as np
from scipy.special import ndtr
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K1=np.asarray(W["conv1_w"])
K2=np.zeros((64,3,11,9))
for y in range(5):
    for x in range(3):
        K2[:,:,2*y:2*y+3,2*x:2*x+5]+=np.einsum("oi,icab->ocab",W["conv2_w"][:,:,y,x],K1)
K3=np.zeros((96,3,27,25))
for y in range(3):
    for x in range(3):
        K3[:,:,8*y:8*y+11,8*x:8*x+9]+=np.einsum("oi,icab->ocab",W["conv3_w"][:,:,y,x],K2)
def summary(K):
    F=np.fft.fft2(K,s=(64,64),axes=(-2,-1))
    E=(abs(F)**2).sum(1)
    f=np.fft.fftfreq(64); fy,fx=np.meshgrid(f,f,indexing="ij")
    r=np.sqrt(fx*fx+fy*fy)
    bands=[(0,.06),(.06,.12),(.12,.20),(.20,.30),(.30,.42),(.42,.72)]
    spec=np.column_stack([E[:,(r>=a)&(r<b)].mean(1) for a,b in bands])
    theta=np.arctan2(fy,fx)
    nonzero=r>.05
    orient=np.column_stack([(E[:,nonzero]*fn(theta[nonzero])).mean(1) for fn in
                            [lambda a:np.cos(2*a),lambda a:np.sin(2*a),lambda a:np.cos(4*a)]])
    return spec,orient
summ={i:summary(k) for i,k in [(1,K1),(2,K2),(3,K3)]}
H=np.array(W["fc2_w"]);H-=H.mean(0)
res={}
for mode in ["linear","centered","bias"]:
    z=H.copy();directions={}
    for name in ["fc1","conv6","conv5","conv4","conv3","conv2"]:
        a=np.asarray(W[name+"_w"]);b=np.asarray(W[name+"_b"])
        if a.ndim==2:M=a.copy();norm=np.linalg.norm(a,axis=1)
        elif name=="conv4":
            M=np.eye(96)
            for i in range(96):M[i,(i//24)*24:(i//24+1)*24]+=a[i].sum((1,2))
            norm=np.sqrt((a*a).sum((1,2,3))+1+2*a[np.arange(96),np.arange(96)%24,1,1])
        else:M=a.sum((2,3));norm=np.sqrt((a*a).sum((1,2,3)))
        if mode=="bias":z=z*ndtr((b+.4*M.sum(1))/(norm+1e-8))
        if mode=="centered":M=M-M.mean(0)
        z=z@M
        if name in ["conv4","conv3","conv2"]:
            level={"conv4":3,"conv3":2,"conv2":1}[name]
            d=z.copy()
            # Quad-relative directions avoid the broad cat/dog contrast.
            for q in [[0,3,5,6],[1,2,4,7]]:d[q]-=d[q].mean(0)
            d/=np.linalg.norm(d,axis=1,keepdims=True)
            directions[level]=d
    print("\nMODE",mode)
    for level,d in directions.items():
        spec,orient=summ[level]
        spec=spec/spec.mean(0,keepdims=True)
        orient=orient/(np.mean(abs(orient),0,keepdims=True)+1e-9)
        print("layer",level,"spectral bands followed by orientation")
        print(np.column_stack([d@spec,d@orient]))
        res[f"{mode}_level{level}"]=d
np.savez("/work/filter_templates.npz",K1=K1,K2=K2,K3=K3,**res)
