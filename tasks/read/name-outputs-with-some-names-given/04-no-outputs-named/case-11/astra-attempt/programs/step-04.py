# WHY: Trace class-specific positive weight connections and separate bright, dark, and texture-filter associations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
F=np.asarray(W["fc2_w"]); H=np.asarray(W["fc1_w"])
K=np.asarray(W["conv1_w"])
dc=K.sum((2,3)); n=np.linalg.norm(K.reshape(32,-1),axis=1)
lum=dc.sum(axis=1)/np.sqrt(3)
tex=np.linalg.norm((K-K.mean((2,3),keepdims=True)).reshape(32,-1),axis=1)
desc=np.column_stack([np.maximum(lum,0),np.maximum(-lum,0),
                      (dc[:,0]-dc[:,2])/np.sqrt(2),
                      (dc[:,1]-(dc[:,0]+dc[:,2])/2)/np.sqrt(1.5),
                      tex])/n[:,None]
print("Descriptor columns: bright, dark, red-blue, green-magenta, texture")
def norm(M):
    return M/np.maximum(M.sum(axis=1,keepdims=True),1e-15)
def trans(V,tau,mode):
    if mode=="sum":
        Z=V.sum((2,3)) if V.ndim==4 else V
    elif mode=="each":
        Z=np.maximum(V,0).sum((2,3)) if V.ndim==4 else np.maximum(V,0)
    if tau:
        Z=Z-np.quantile(Z,tau,axis=1,keepdims=True)
    return norm(np.maximum(Z,0))
save={}
for mode in ("sum","each"):
    for tau in (0,.5,.8,.9):
        Q=norm(np.maximum(F,0))
        Q=Q@trans(H,tau,mode)
        for i in (6,5,4,3,2):
            if i==4:
                T=np.zeros((96,96))
                v=trans(np.asarray(W["conv4_w"]),tau,mode)
                for g in range(4):
                    T[24*g:24*(g+1),24*g:24*(g+1)]=v[24*g:24*(g+1)]
                T=(T+np.eye(96))/2
            else:
                T=trans(np.asarray(W[f"conv{i}_w"]),tau,mode)
            Q=Q@T
        Q=Q-Q.mean(axis=0)
        D=Q@desc
        D=D/np.maximum(D.std(axis=0),1e-15)
        print(mode,tau,"\n",D)
        save[f"{mode}{tau}"]=Q
np.savez("/work/positive_paths.npz",**save)
# Signed path associations in the same descriptor system.
P=np.load("/work/path_variants.npz")["center1"]
D=(P*n[None,:])@desc
D=D/np.maximum(D.std(axis=0),1e-15)
print("Signed centered product descriptors:\n",D)
