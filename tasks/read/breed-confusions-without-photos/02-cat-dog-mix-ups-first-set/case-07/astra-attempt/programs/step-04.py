# WHY: Analyze weight sparsity and solve bias-versus-weight consistency equations; these are tensor-only calculations, not network evaluations.
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import ndtr
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=170)
A=W["fc1_w"]; F=W["fc2_w"]
s=A.sum(axis=1); n=np.linalg.norm(A,axis=1)
print("fc1 row-sum percentiles",np.percentile(s,[0,10,25,50,75,90,100]))
print("fc1 row-norm percentiles",np.percentile(n,[0,10,25,50,75,90,100]))
print("head row mean, positive and negative norms")
print(np.c_[F.mean(1),np.linalg.norm(np.maximum(F,0),axis=1),np.linalg.norm(np.minimum(F,0),axis=1)])
for i in range(128):
    if n[i]>.8 or abs(s[i])>1.5:
        print("head neuron",i,"sum/norm/b",s[i],n[i],W["fc1_b"][i],"out",F[:,i])
for layer in range(2,7):
    K=W[f"conv{layer}_w"]
    if layer==4:
        T=np.zeros((96,96))
        for g in range(4):
            T[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24].sum(axis=(2,3))
    else:T=K.sum(axis=(2,3))
    b=W[f"conv{layer}_b"]
    # Ridge stabilizes the tensor equation around a shared scale.
    shared=max(0., -T.sum(axis=1)@b/(T.sum(axis=1)@T.sum(axis=1)))
    reg=.1*np.linalg.norm(T,2)
    fit=lsq_linear(np.vstack([T,reg*np.eye(T.shape[1])]),
                   np.r_[-b,reg*np.full(T.shape[1],shared)],
                   bounds=(0,np.inf))
    print("layer",layer,"shared scale",shared,"tensor residual",np.linalg.norm(T@fit.x+b)/np.linalg.norm(b),
          "coefficient percentiles",np.percentile(fit.x,[0,10,50,90,100]))
    np.save("/work/bias_coeff_"+str(layer)+".npy",fit.x)
# Backward products with only fc1 row-statistic gates; convolution gates remain scalar.
K1=W["conv1_w"]; L=K1.sum(axis=1)
texture=np.linalg.norm((L-L.mean(axis=(1,2),keepdims=True)),axis=(1,2))
DC=K1.sum(axis=(2,3))
for scale in [0,.5,1.,2.,4.]:
    gate=np.ones(128) if scale==0 else ndtr(scale*s/n)
    M=(F*gate)@A
    for layer in [6,5,4,3,2]:
        K=W[f"conv{layer}_w"]
        if layer==4:
            T=np.eye(96)
            for g in range(4):
                T[g*24:(g+1)*24,g*24:(g+1)*24]+=K[g*24:(g+1)*24].sum(axis=(2,3))
        else:T=K.sum(axis=(2,3))
        M=M@T
    M-=M.mean(0)
    print("head gate scale",scale)
    print("pair differences: gray texture, R-G, R-B, luminance")
    D=np.array([M[c]-M[d] for c,d in [(0,4),(3,1),(5,2),(6,7)]])
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    print(np.c_[D@texture,D@(DC[:,0]-DC[:,1]),D@(DC[:,0]-DC[:,2]),D@DC.sum(1)])
