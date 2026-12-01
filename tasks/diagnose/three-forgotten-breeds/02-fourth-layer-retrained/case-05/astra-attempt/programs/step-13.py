# WHY: Compare conv4 class-direction gains using covariance-like Gram matrices derived solely from weights.
import numpy as np
w=np.load("/work/weights.npz"); s=np.load("/work/linear_stats.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
D=s["D"]; D/=np.linalg.norm(D,axis=1,keepdims=True)
B=s["B"]; R=np.eye(96)+B
C3=w["conv3_w"]; C5=w["conv5_w"]
def corr(G):
    z=np.sqrt(np.maximum(np.diag(G),1e-15))
    return G/z[:,None]/z[None,:]
def quad(A,G):
    return np.einsum("ji,ik,jk->j",A,G,A)
G3={}
G3["flat"]=corr(C3.reshape(96,-1)@C3.reshape(96,-1).T)
T=C3.sum((2,3)); G3["dc"]=corr(T@T.T)
for k,G in list(G3.items()):
    # Rectified-Gaussian kernel is used only as a transformation of a weight Gram matrix.
    c=np.clip(G,-1,1)
    G3[k+"_kernel"]=corr((np.sqrt(1-c*c)+(np.pi-np.arccos(c))*c-1)/(2*np.pi))
G5={}
T=C5.transpose(1,0,2,3).reshape(96,-1)
G5["flat"]=corr(T@T.T); G5["dc"]=corr(s["P5"].T@s["P5"])
for name,G in G3.items():
    gain=np.sqrt(quad(D@R,G)/quad(D,G))
    match=quad(D@R,G)/quad(D@R,np.eye(96))
    print("G3",name,"gain",gain,"relative power",match)
for name,G in G5.items():
    print("G5",name,"D energy",quad(D,G))
for name,G in G3.items():
    for lam in [0,.25,.5,1]:
        A=np.eye(96)+lam*B
        e=quad(D@A,G)
        print("norm",name,lam,np.round(np.sqrt(e),3))
# Weight-only input/output channel Gram asymmetries for full 3x3 grouped kernels.
Gin=np.zeros((96,96)); Gout=np.zeros((96,96))
for g in range(4):
    c=w["conv4_w"][24*g:24*(g+1)]
    v=c.reshape(24,-1); Gout[24*g:24*(g+1),24*g:24*(g+1)]=v@v.T
    v=c.transpose(1,0,2,3).reshape(24,-1); Gin[24*g:24*(g+1),24*g:24*(g+1)]=v@v.T
print("C4 full Gram class ratio",quad(D,Gout)/quad(D,Gin))
print("C4 full Gram class energy",quad(D,Gout))
