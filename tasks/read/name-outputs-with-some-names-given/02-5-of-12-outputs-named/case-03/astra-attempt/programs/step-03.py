# WHY: Relate class-weight paths to colour and spatial-frequency descriptors of conv1 filters.
# All intermediate arrays are weight-derived directions, not activations for an input.
import numpy as np
K1=np.asarray(W["conv1_w"])
dc=K1.sum((2,3))
norm=np.linalg.norm(K1.reshape(32,-1),axis=1)
lum=K1.mean(1)
lumdc=lum.sum((1,2))
ac=np.linalg.norm((lum-lum.mean((1,2),keepdims=True)).reshape(32,-1),axis=1)
colour=np.linalg.norm((K1-K1.mean(1,keepdims=True)).reshape(32,-1),axis=1)
dx=np.linalg.norm(np.diff(lum,axis=2).reshape(32,-1),axis=1)
dy=np.linalg.norm(np.diff(lum,axis=1).reshape(32,-1),axis=1)
desc=np.column_stack([lumdc/norm,(dc[:,0]-dc[:,2])/norm,
                     (dc[:,1]-(dc[:,0]+dc[:,2])/2)/norm,
                     ac/norm,colour/norm,dx/norm,dy/norm])
names=["luma_dc","red_minus_blue","green_opponent","luma_ac","chroma_energy","dx_energy","dy_energy"]
print("First-layer descriptors:",names)
print(np.round(np.column_stack([np.arange(32),norm,desc]),3))
def mat(layer,normalize=False):
    K=np.asarray(W[f"conv{layer}_w"]).copy()
    if normalize:
        K/=np.linalg.norm(K.reshape(K.shape[0],-1),axis=1)[:,None,None,None]
    if layer==4:
        M=np.zeros((96,96))
        for g in range(4):
            M[24*g:24*(g+1),24*g:24*(g+1)]=K[24*g:24*(g+1)].sum((2,3))
        return M+np.eye(96)
    return K.sum((2,3))
F=np.asarray(W["fc2_w"])
A=np.asarray(W["fc1_w"])
saved={}
for mode in ["signed","positive_direction","positive_weights"]:
    for normalized in [False,True]:
        aa=A/np.linalg.norm(A,axis=1)[:,None] if normalized else A
        d=F.copy()
        for M in [aa]+[mat(i,normalized) for i in [6,5,4,3,2]]:
            if mode=="positive_direction":
                d=np.maximum(d,0)@M
            elif mode=="positive_weights":
                d=d@np.maximum(M,0)
            else:
                d=d@M
        key=mode+("_normalized" if normalized else "")
        saved[key]=d
        z=d/np.linalg.norm(d,axis=1)[:,None]
        print("\n",key,"descriptor contractions")
        print(np.round(z@desc,3))
        print("RGB kernel sums (unit-norm class direction):")
        print(np.round(z@dc,3))
        print("highest conv1 coefficients", [np.argsort(v)[-5:][::-1].tolist() for v in z])
np.savez("/work/lowlevel_paths.npz", descriptors=desc, conv1_dc=dc, **saved)
