# WHY: Construct adjoint weight templates respecting convolution padding and
# spatial dimensions, using uniform pooling coefficients rather than any input.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=3,suppress=True,linewidth=170)

def balance(k,p):
    if p==0:return k
    shape=k.shape
    a=k.reshape(shape[0],-1)
    u,s,v=np.linalg.svd(a,full_matrices=False)
    return ((u*(s/(s*s+(np.median(s)*.5)**2)**p))@v).reshape(shape)
def adj(d,k,oh,ow,stride=1,pad=(0,0),dil=1):
    n,co,h,w=d.shape
    _,ci,kh,kw=k.shape
    z=np.zeros((n,ci,oh+2*pad[0],ow+2*pad[1]))
    for y in range(kh):
        for x in range(kw):
            z[:,:,y*dil:y*dil+h*stride:stride,x*dil:x*dil+w*stride:stride]+=np.einsum("noyx,oi->niyx",d,k[:,:,y,x],optimize=True)
    return z[:,:,pad[0]:pad[0]+oh,pad[1]:pad[1]+ow]
def norm(d):
    return d/np.maximum(np.sqrt(np.mean(d*d,axis=tuple(range(1,d.ndim)),keepdims=True)),1e-12)
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
K4=np.zeros((96,96,3,3))
for g in range(4):K4[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24]
K4[:,:,1,1]+=np.eye(96)
res={}
for p in [0,.25,.5]:
    for rect in [False,True]:
        d=F@balance(W["fc1_w"],p)
        if rect:d=np.maximum(d,0)
        d=np.broadcast_to(norm(d)[:,:,None,None],(12,128,8,8)).copy()/64
        for i,hw,stride,pad,dil in [(6,8,1,(3,0),1),(5,8,1,(0,3),1),(4,8,1,(1,1),1),(3,16,1,(2,2),2),(2,32,2,(2,1),1),(1,64,2,(1,2),1)]:
            if i==3:d=np.repeat(np.repeat(d,2,axis=2),2,axis=3)/4
            k=K4 if i==4 else W[f"conv{i}_w"]
            d=adj(d,balance(k,p),hw,hw,stride,pad,dil)
            if rect and i>1:d=np.maximum(d,0)
            d=norm(d)
        res[f"p{p}_rect{rect}"]=d
        sm=gaussian_filter(d,(0,0,2,2))
        rgb=sm[:,:,16:48,16:48].mean(axis=(2,3))
        rgb-=rgb.mean(axis=0)
        print(f"p{p}_rect{rect}","central RGB, luma, warm:\n",np.column_stack((rgb,rgb.sum(axis=1),rgb[:,0]-rgb[:,2])))
np.savez("/work/boundary_templates.npz",**res)
chars=" .:-=+*#%@"
a=gaussian_filter(res["p0.25_rectFalse"],(0,0,2.5,2.5))
a=(a+a[:,:,:,::-1])/2
a-=a.mean(axis=0)
for u in range(12):
    m=a[u].mean(axis=0)[::3,::3]
    idx=np.clip(np.round((m/max(abs(m).max(),1e-12)+1)*4.5),0,9).astype(int)
    print("UNIT",u,"symmetric linear template")
    for row in idx:print("".join(chars[i] for i in row))
