# WHY: Complete the bias-weighted matrix-product analysis without modifying any supplied array.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
A={}
for i in (2,3,5,6):
    A[i]=np.asarray(W[f"conv{i}_w"]).sum((2,3))
A[4]=np.zeros((96,96))
v=np.asarray(W["conv4_w"]).sum((2,3))
for g in range(4):
    A[4][24*g:24*(g+1),24*g:24*(g+1)]=v[24*g:24*(g+1)]
F=np.array(W["fc2_w"],copy=True); F-=F.mean(axis=0)
H=np.asarray(W["fc1_w"])
K=np.asarray(W["conv1_w"]); dc=K.sum((2,3))
lum=dc.sum(axis=1)/np.sqrt(3)
tex=np.linalg.norm((K-K.mean((2,3),keepdims=True)).reshape(32,-1),axis=1)
desc=np.column_stack([lum,dc[:,0]-dc[:,2],np.maximum(lum,0),np.maximum(-lum,0),tex])
save={}
for strength in (.25,.5,1,2):
    def diag(i):
        b=np.asarray(W[f"conv{i}_b"])
        return .5*(1+np.tanh(strength*b/max(b.std(),1e-9)))
    P=F@H
    for i in (6,5,4,3,2):
        P=P*diag(i)
        if i==4:
            P=P@(np.eye(96)+.5*A[4])
        else:
            P=P@A[i]
    P=P*diag(1)
    save[str(strength)]=P
    D=P@desc
    D/=np.maximum(D.std(axis=0),1e-12)
    print("bias weighting",strength,"columns luminosity, red-blue, bright, dark, texture:\n",D)
np.savez("/work/bias_paths.npz",**save)
print("All original arrays still read-only:", all(not np.asarray(W[k]).flags.writeable for k in W))
