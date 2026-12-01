# WHY: Compare signed channel paths under coefficient normalisation and bias-to-norm weighting.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=2,suppress=True,linewidth=220)
F=np.array(W["fc2_w"]); F-=F.mean(0)
H=np.array(W["fc1_w"])
colorch=[2,4,5,7,8,10,15,16,20,21,22,23,31]
def mat(l):
    K=np.array(W[f"conv{l}_w"]); M=K.sum((2,3))
    if l==4:
        Q=np.zeros((96,96))
        for i in range(96): Q[i,(i//24)*24:(i//24+1)*24]=M[i]
        M=Q+np.eye(96)
    return M
def polar(M,p):
    U,s,V=np.linalg.svd(M,full_matrices=False)
    return (U*s**p)@V
out={}
for mode in ["raw","bias","rownorm","polar.5","polar0","center","centerbias"]:
    A=F@H
    for l in range(6,1,-1):
        M=mat(l)
        K=np.array(W[f"conv{l}_w"])
        n=np.linalg.norm(K.reshape(len(K),-1),axis=1)
        if mode in ["bias","centerbias"]:
            gate=expit(np.asarray(W[f"conv{l}_b"])/(n+1e-9))
            A=A*gate
        if mode=="rownorm": M=M/(n[:,None]+1e-9)
        if mode=="polar.5": M=polar(M,.5)
        if mode=="polar0": M=polar(M,0)
        if mode.startswith("center"): M=M-M.mean(0,keepdims=True)
        A=A@M
    A=A-A.mean(0)
    A=A/np.linalg.norm(A,axis=1,keepdims=True)
    out[mode]=A
    print("\nMODE",mode,"columns",colorch)
    print(np.round(A[:,colorch],2))
    # Descriptors of conv1 coefficients only.
    K1=np.array(W["conv1_w"])
    dc=K1.sum((2,3))
    n=np.linalg.norm(K1.reshape(32,-1),axis=1)
    lum=dc.sum(1)/np.sqrt(3)
    red=(dc[:,0]-dc[:,2])/np.sqrt(2)
    green=(2*dc[:,1]-dc[:,0]-dc[:,2])/np.sqrt(6)
    dcdesc=np.stack([lum,red,green],axis=1)/(n[:,None]+1e-9)
    print("Luminance / red-blue / green-magenta:",np.round(A@dcdesc,3))
np.savez("/work/channel_variants.npz",**out)
