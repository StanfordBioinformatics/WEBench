# WHY: Project conv5's anomalous folded weight/bias relation onto directions derived solely from unchanged downstream weights.
import numpy as np
z=np.load("/work/weights.npz")
C=z["fc2_w"]-z["fc2_w"].mean(0); F=z["fc1_w"]
B=z["conv6_w"].sum((2,3))
A=z["conv5_w"].sum((2,3)); b=z["conv5_b"]; t=A.sum(1)
R=dict(np.load("/work/reverse.npz"))
R["posC_signed6"]=np.maximum(C,0)@F@B
R["signed_pos5"]=np.maximum(C@F@B,0)
R["posC_pos6_pos5"]=np.maximum(np.maximum(np.maximum(C,0)@F,0)@B,0)
# Subtract the component common to all classes before comparing directions.
for name,D in R.items():
    D=D-D.mean(0)
    D=D/np.linalg.norm(D,axis=1)[:,None]
    scores=[]
    for mu in [.25,.4,.55,.7,1.0]:
        e=b+mu*t
        e=e-e.mean()
        scores.append(D@e)
    scores=np.stack(scores,1)
    print("\n",name,": columns mu=.25,.4,.55,.7,1")
    print(np.round(scores,3))
    print("lowest three per column",[np.argsort(scores[:,k])[:3].tolist() for k in range(5)])
print("\nConv5 inconsistency singular values after bias-proportional row correction:")
for mu in [.4,.6,.8]:
    E=A+b[:,None]/(96*mu)
    E-=E.mean(0,keepdims=True)
    U,s,V=np.linalg.svd(E,full_matrices=False)
    print(mu,np.round(s[:12],3))
