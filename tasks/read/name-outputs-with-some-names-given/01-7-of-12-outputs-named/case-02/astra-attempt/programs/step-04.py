# WHY: Check weight-space relationships under class centering and shared-direction removal,
# and inspect backward algebraic color signatures. No network is evaluated.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
dogs=[0,1,4,5,6,8,9,10,11]
cats=[2,3,7]
A=np.asarray(W["fc2_w"])
B=np.asarray(W["fc1_w"])
K={}
for l in [1,2,3,5,6]:
    K[l]=W[f"conv{l}_w"].sum(axis=(2,3))
K[4]=np.eye(96)
for g in range(4):
    K[4][24*g:24*g+24,24*g:24*g+24]+=W["conv4_w"][24*g:24*g+24].sum(axis=(2,3))

for name, X in [("fc2",A),("head product",A@B),("through conv6",A@B@K[6])]:
    for mode in ["dog centered","species direction removed"]:
        Z=X[dogs]-X[dogs].mean(axis=0)
        if mode=="species direction removed":
            v=X[cats].mean(0)-X[dogs].mean(0)
            v=v/np.linalg.norm(v)
            Z=Z-(Z@v)[:,None]*v
        C=Z@Z.T/np.outer(np.linalg.norm(Z,axis=1),np.linalg.norm(Z,axis=1))
        print(name,mode,"unit order:",dogs)
        print(C)

for mode in ["positive backward coefficients","centered positive backward coefficients"]:
    D=A-A.mean(0)
    for M in [B,K[6],K[5],K[4],K[3],K[2]]:
        D=np.maximum(D,0)@M
        if mode.startswith("centered"):
            D=D-D.mean(0)
        D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-12)
    rgb=np.maximum(D,0)@K[1]
    print(mode,"RGB path summaries, not image responses:")
    print(rgb)
