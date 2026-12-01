# WHY: Test whether downstream-curvature preconditioning makes the two-class parameter signature clearer.
import numpy as np
from itertools import combinations
from scipy.optimize import lsq_linear
from collections import Counter
Z=np.load("/work/source_weights.npz"); D=np.load("/work/directions.npz")
A=Z["conv5_w"].reshape(128,-1); b=Z["conv5_b"]; m=A.mean(1)
H=Z["fc1_w"]; F=Z["fc2_w"]; F=F-F.mean(0)
B=Z["conv6_w"][:,:,:,0]; C=D["C6"]
base=np.column_stack([np.ones(128),b]); R=np.eye(128)-base@np.linalg.pinv(base); target=R@m
gram6=np.einsum("ois,ojs->ij",B,B)
grams={
"conv6_full":gram6,
"conv6_sum":C.T@C,
"head_sum":(H@C).T@(H@C),
"head_full":sum((H@B[:,:,s]).T@(H@B[:,:,s]) for s in range(7)),
"class_sum":D["D5"].T@D["D5"],
"mixed":.5*gram6 + .5*np.diag(np.diag(gram6))}
raws={"signed":D["D5"],
      "pos_head":np.maximum(F,0)@H@C,
      "gated":np.maximum(np.maximum(F,0)@H,0)@C}
records=[]; counter=Counter()
for gname,G in grams.items():
    for ridge in [.01,.03,.1,.3,1,3,10]:
        Gr=G+ridge*np.trace(G)/128*np.eye(128)
        for tname,T in raws.items():
            Q=np.linalg.solve(Gr,T.T).T
            Q/=np.linalg.norm(Q,axis=1,keepdims=True)
            P=R@Q.T; rankings=[]
            for pair in combinations(range(12),2):
                X=P[:,pair]; c=lsq_linear(X,target,bounds=(-np.inf,0),tol=1e-9).x
                rankings.append((np.linalg.norm(X@c-target),pair,c))
            rankings.sort(key=lambda q:q[0])
            err,pair,c=rankings[0]; counter[pair]+=1
            records.append((err,gname,ridge,tname,pair,c))
print("Winning pairs:",counter)
for err,gn,reg,tn,p,c in sorted(records,key=lambda q:q[0])[:30]:
    print(gn,reg,tn,p,"relative residual",round(err/np.linalg.norm(target),4),"coeff",np.round(c,5))
