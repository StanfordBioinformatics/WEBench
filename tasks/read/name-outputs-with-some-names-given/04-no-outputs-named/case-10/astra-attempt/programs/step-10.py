# WHY: Test robustness of weight-derived color directions to fixed bias/norm reweightings.
# The diagonal factors are parameter statistics, not gates measured on any input.
import numpy as np
from scipy.special import ndtr
W=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
F=W["fc2_w"]; C=F-F.mean(0)
rgb=W["conv1_w"].sum((2,3))
M={i:W[f"conv{i}_w"].sum((2,3)) for i in [2,3,5,6]}
K4=np.zeros((96,96))
for g in range(4):
    K4[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24].sum((2,3))
M[4]=np.eye(96)+K4
results={}
for scale in [.5,1.,2.,4.]:
    p=ndtr(W["fc1_b"]/(scale*np.linalg.norm(W["fc1_w"],axis=1)+1e-12))
    T=(C*p)@W["fc1_w"]
    for i in [6,5,4,3,2]:
        norm=np.linalg.norm(W[f"conv{i}_w"].reshape(len(W[f"conv{i}_b"]),-1),axis=1)
        p=ndtr(W[f"conv{i}_b"]/(scale*norm+1e-12))
        T=(T*p)@M[i]
        T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-12
    p=ndtr(W["conv1_b"]/(scale*np.linalg.norm(W["conv1_w"].reshape(32,-1),axis=1)+1e-12))
    R=(T*p)@rgb
    R-=R.mean(0)
    results[str(scale)]=R
    print("\nscale",scale,"columns R,G,B,warmth R-B,luminance sum")
    print(np.c_[R,R[:,0]-R[:,2],R.sum(1)])
np.savez("/work/bias_weighted_colors.npz",**results)
