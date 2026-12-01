# WHY: Test robustness of class-direction quadratic alignments to predefined weight normalizations and coefficient gating conventions.
import numpy as np
from scipy.special import expit
w=np.load("/work/weights.npz"); pa=np.load("/work/path_analysis.npz")
F=w["fc2_w"]; F-=F.mean(0)
H=w["fc1_w"]; B=pa["A6"]; C=pa["A5"]; A=pa["A4"]
sH=np.linalg.norm(H,axis=1)
sB=np.linalg.norm(w["conv6_w"].reshape(128,-1),axis=1)
sC=np.linalg.norm(w["conv5_w"].reshape(128,-1),axis=1)
def whiten_score(D):
    D=D-D.mean(0)
    G=D@D.T
    e,V=np.linalg.eigh(G)
    L=(V*np.where(e>1e-9,1/np.sqrt(np.maximum(e,1e-9)),0))@V.T
    Q=L@D
    return np.diag(Q@A@Q.T)
rows=[]; labels=[]
for power in [0,.5,1]:
    HH=H/sH[:,None]**power
    BB=B/sB[:,None]**power
    CC=C/sC[:,None]**power
    for head in ["signed","positive","topquartile"]:
        if head=="signed": T=F.copy()
        elif head=="positive": T=np.maximum(F,0)
        else: T=F*(F>np.quantile(F,.75,axis=1,keepdims=True))
        for slope in [0,.1,.3,1.]:
            # A leaky coefficient selector acts on backward weight directions, not on network activations.
            R=T@HH
            R=np.maximum(R,0)+slope*np.minimum(R,0)
            R=R@BB
            R=np.maximum(R,0)+slope*np.minimum(R,0)
            D=R@CC
            q=whiten_score(D)
            rows.append(q); labels.append(f"norm{power}_{head}_leak{slope}")
            print(labels[-1],"lowest",np.argsort(q)[:6],"scores",np.round(q,3))
S=np.array(rows)
rank=np.argsort(np.argsort(S,axis=1),axis=1)
print("\nMean ranks",np.round(rank.mean(0),2))
print("Times in lowest three",np.sum(rank<3,axis=0))
np.savez("/work/robust_scores.npz",scores=S,labels=np.array(labels))
