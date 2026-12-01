# WHY: Construct spatial weight templates by reverse kernel composition.
# All starting coefficients derive from head weights; no source-network evaluation occurs.
import numpy as np
from scipy.ndimage import gaussian_filter
def transpose_kernels(D,K,out_hw,stride=(1,1),padding=(0,0),dilation=(1,1),groups=1):
    n,co,hi,wi=D.shape
    ci=K.shape[1]*groups
    ho,wo=out_hw
    R=np.zeros((n,ci,ho,wo))
    for a in range(K.shape[2]):
        iy=np.arange(hi)*stride[0]-padding[0]+a*dilation[0]
        sy=np.where((iy>=0)&(iy<ho))[0]; ty=iy[sy]
        for b in range(K.shape[3]):
            ix=np.arange(wi)*stride[1]-padding[1]+b*dilation[1]
            sx=np.where((ix>=0)&(ix<wo))[0]; tx=ix[sx]
            if not len(sy) or not len(sx): continue
            for g in range(groups):
                cs=slice(g*(co//groups),(g+1)*(co//groups))
                ins=slice(g*(ci//groups),(g+1)*(ci//groups))
                Q=np.einsum("noyx,oi->niyx",D[:,cs][:,:,sy][:,:,:,sx],K[cs,:,a,b],optimize=True)
                for v,y in enumerate(ty):
                    R[:,ins,y,tx]+=Q[:,:,v,:].transpose(2,0,1) if False else 0
                # np.ix_ ensures channel-first indexing.
                R[np.ix_(np.arange(n),np.arange(ci)[ins],ty,tx)]+=Q
    return R
def decode(W,start,spatial="center",center=False,power=1):
    D=start.copy()
    D=np.maximum(D,0)
    D=D[:,:,None,None]*np.ones((1,1,8,8))
    if spatial=="center":
        yy,xx=np.mgrid[:8,:8]
        D*=np.exp(-((yy-3.5)**2+(xx-3.5)**2)/(2*.7**2))[None,None]
    hist={}
    for i in [6,5,4,3,2,1]:
        if center: D=D-D.mean(0,keepdims=True)
        D=np.maximum(D,0)**power
        D/=np.sqrt((D*D).mean((1,2,3),keepdims=True))+1e-12
        hist[i]=D.copy()
        if i==6: D=transpose_kernels(D,W["conv6_w"],(8,8),padding=(3,0))
        if i==5: D=transpose_kernels(D,W["conv5_w"],(8,8),padding=(0,3))
        if i==4: D=D+transpose_kernels(D,W["conv4_w"],(8,8),padding=(1,1),groups=4)
        if i==3:
            D=np.repeat(np.repeat(D,2,2),2,3)/4
            D=transpose_kernels(D,W["conv3_w"],(16,16),padding=(2,2),dilation=(2,2))
        if i==2: D=transpose_kernels(D,W["conv2_w"],(32,32),stride=(2,2),padding=(2,1))
        if i==1: D=transpose_kernels(D,W["conv1_w"],(64,64),stride=(2,2),padding=(1,2))
    return D,hist
F=W["fc2_w"]-W["fc2_w"].mean(0)
start=np.maximum(F,0)@W["fc1_w"]
D,H=decode(W,start)
np.savez("/work/spatial_templates.npz",D=D,**{f"h{i}":v for i,v in H.items()})
# Save functions for further algebraic weight analysis.
import inspect
# Function source is stored explicitly from this process's input if available later;
# write only the reusable transposed-kernel routine here.
src = '''import numpy as np
def transpose_kernels(D,K,out_hw,stride=(1,1),padding=(0,0),dilation=(1,1),groups=1):
    n,co,hi,wi=D.shape; ci=K.shape[1]*groups; ho,wo=out_hw
    R=np.zeros((n,ci,ho,wo))
    for a in range(K.shape[2]):
        iy=np.arange(hi)*stride[0]-padding[0]+a*dilation[0]
        sy=np.where((iy>=0)&(iy<ho))[0]; ty=iy[sy]
        for b in range(K.shape[3]):
            ix=np.arange(wi)*stride[1]-padding[1]+b*dilation[1]
            sx=np.where((ix>=0)&(ix<wo))[0]; tx=ix[sx]
            if not len(sy) or not len(sx): continue
            for g in range(groups):
                cs=slice(g*(co//groups),(g+1)*(co//groups))
                ins=slice(g*(ci//groups),(g+1)*(ci//groups))
                Q=np.einsum("noyx,oi->niyx",D[:,cs][:,:,sy][:,:,:,sx],K[cs,:,a,b],optimize=True)
                R[np.ix_(np.arange(n),np.arange(ci)[ins],ty,tx)]+=Q
    return R
'''
open("/work/weight_templates.py","w").write(src)
chars=" .:-=+*#%@"
for u in range(12):
    T=gaussian_filter(D[u].mean(0),1.5)[::2,::2]
    T=(T-T.min())/(T.max()-T.min()+1e-12)
    print("UNIT",u,"template mean RGB", D[u].mean((1,2)))
    for row in T: print("".join(chars[min(9,int(x*10))]*2 for x in row))
