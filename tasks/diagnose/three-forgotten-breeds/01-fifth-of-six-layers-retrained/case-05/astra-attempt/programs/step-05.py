# WHY: Compare adjacent-layer weight geometry using several fixed normalizations.
import numpy as np
from scipy.fft import dct
z=np.load("/work/weights.npz"); w={k:z[k] for k in z.files}
F=w["fc2_w"]; H=w["fc1_w"]
A=w["conv6_w"][:,:,:,0]; B=w["conv5_w"][:,:,0,:]
D=(F-F.mean(0))@H@A.sum(2)
D=D/np.linalg.norm(D,axis=1,keepdims=True)
def corr(K):
    return K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
def report(X,Y,label):
    off=~np.eye(128,dtype=bool)
    scale=np.sum(X[off]*Y[off])/np.sum(Y[off]**2)
    R=X-scale*Y
    score=np.einsum("ji,ik,jk->j",D,R,D)
    print(label,"scale",round(scale,4),"corr",round(np.corrcoef(X[off],Y[off])[0,1],4))
    print("residual",np.round(score,3))
    print("lowest",np.argsort(score)[:6])
    ev,U=np.linalg.eigh(R)
    proj=(D@U[:,:5])**2
    print("negative eig",np.round(ev[:5],3),"class negative overlap",np.round(proj.sum(1),3))
for mode in ["full","dc","ac","low","high"]:
    Ac=dct(A,axis=2,norm="ortho"); Bc=dct(B,axis=2,norm="ortho")
    sl={"full":slice(None),"dc":slice(0,1),"ac":slice(1,None),"low":slice(0,3),"high":slice(3,None)}[mode]
    BF=Bc[:,:,sl].reshape(128,-1)
    AF=Ac[:,:,sl].transpose(1,0,2).reshape(128,-1)
    X=BF@BF.T; Y=AF@AF.T
    report(X,Y,mode+" raw")
    report(corr(X),corr(Y),mode+" corr")
