# WHY: Examine class relationships at several weight-only projection depths and
# tabulate spectral characteristics of the learned first-layer filters.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def cos(A):
    n=np.linalg.norm(A,axis=1)
    return A@A.T/np.maximum(n[:,None]*n[None,:],1e-30)
def normrows(A):
    return A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-30)
F=np.array(W["fc2_w"]); F-=F.mean(0)
H=np.array(W["fc1_w"])
M={}
for i in [2,3,5,6]:
    K=np.array(W[f"conv{i}_w"])
    # Filter norm normalization does not depend on an input or activation.
    M[i]=K.sum((2,3))/np.linalg.norm(K.reshape(len(K),-1),axis=1)[:,None]
K=np.array(W["conv4_w"])
B=np.zeros((96,96))
for g in range(4): B[24*g:24*(g+1),24*g:24*(g+1)]=K[24*g:24*(g+1)].sum((2,3))
M[4]=np.eye(96)+B
for method in ["linear", "positive_direction", "centered_positive_direction"]:
    A=F@H
    print("\nMETHOD",method)
    print("at conv6 pair cos",[round(cos(A)[a,b],3) for a,b in [(1,5),(4,5),(3,2),(7,2),(10,0),(11,0)]])
    for i in range(6,1,-1):
        if method != "linear": A=np.maximum(A,0)
        A=A@M[i]
        if method=="centered_positive_direction": A-=A.mean(0)
        print("below",i,"cos:\n",cos(A) if i in [5,3,2] else "")
# conv1 spatial frequencies, brightness and opponent colour coefficients.
K=np.array(W["conv1_w"])
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
R=np.einsum("qc,ochw->oqhw",Q,K)
norm=np.linalg.norm(K.reshape(32,-1),axis=1)
dc=R.sum((2,3))
fft=np.fft.rfft2(R,s=(16,16))
print("\nconv1: unit norm, DC(luminance,red-blue,magenta-green), luminance energy fraction, highfreq fraction")
fy=np.fft.fftfreq(16)[:,None]; fx=np.fft.rfftfreq(16)[None,:]
hi=(fx**2+fy**2)>0.15
for c in range(32):
    lum=np.sum(R[c,0]**2)/norm[c]**2
    hf=np.sum(abs(fft[c])**2*hi[None,:,:])/np.sum(abs(fft[c])**2)
    print(c,round(norm[c],3),np.round(dc[c],3),round(lum,3),round(hf,3))
