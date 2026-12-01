# WHY: Back-project output weight coefficients through transposed convolution tensors to compare class connectivity with conv2 anomalies.
import numpy as np
z=np.load("/work/weights.npz"); old=np.load("/work/channel_paths.npz")
p=lambda a:np.maximum(a,0)
def adj(v,w,pad,dil=1,groups=1):
    n,oc,h,ww=v.shape
    ic=w.shape[1]*groups
    r=np.zeros((n,ic,h,ww))
    for g in range(groups):
        og=slice(g*oc//groups,(g+1)*oc//groups)
        ig=slice(g*ic//groups,(g+1)*ic//groups)
        for ky in range(w.shape[2]):
            dy=ky*dil-pad[0]
            sy=slice(max(0,-dy),min(h,h-dy))
            ty=slice(max(0,dy),min(h,h+dy))
            for kx in range(w.shape[3]):
                dx=kx*dil-pad[1]
                sx=slice(max(0,-dx),min(ww,ww-dx))
                tx=slice(max(0,dx),min(ww,ww+dx))
                r[:,ig,ty,tx]+=np.einsum("nohw,oi->nihw",v[:,og,sy,sx],w[og,:,ky,kx],optimize=True)
    return r
results={}
C=z["conv2_w"].reshape(64,-1)
for start in ["positive","contrast","signed"]:
    f=z["fc2_w"].copy()
    if start=="positive": f=p(f)
    if start=="contrast": f=f-f.mean(0)
    f=p(f@z["fc1_w"])
    for mode in ["uniform","center","corners"]:
        pos=np.zeros((8,8))
        if mode=="uniform": pos[:]=1/64
        elif mode=="center": pos[3:5,3:5]=.25
        else: pos[1,1]=pos[1,6]=pos[6,1]=pos[6,6]=.25
        v=f[:,:,None,None]*pos[None,None]
        v=p(adj(v,z["conv6_w"],(3,0)))
        v=p(adj(v,z["conv5_w"],(0,3)))
        v=p(v+adj(v,z["conv4_w"],(1,1),groups=4))
        v=np.repeat(np.repeat(v,2,2),2,3)/4
        v=p(adj(v,z["conv3_w"],(2,2),dil=2))
        a=v.sum((2,3)); a/=np.linalg.norm(a,axis=1,keepdims=True)
        results[start+"_"+mode]=a
        print("\n",start,mode,"class: norm-correlation, mean-correlation, skew-correlation, projected bias, DC-negative norm")
        for j in range(16):
            vals=[]
            for k in ["norm","mean","skew"]:
                q=old[k]; vals.append(a[j]@((q-q.mean())/q.std()))
            D=(a@z["conv2_w"].sum((2,3)))[j]
            vals += [a[j]@z["conv2_b"],np.linalg.norm(np.minimum(D,0))]
            print(j,*np.round(vals,3))
np.savez("/work/spatial_paths.npz",**results)
