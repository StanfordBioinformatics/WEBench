# WHY: Check the scale and alignment of the proposed weight transfer under two weight-derived metrics.
import numpy as np
A=np.asarray(W["fc2_w"]); C=A-A.mean(0); F=np.asarray(W["fc1_w"])
coef=np.load("/work/color_logit_transfer.npz")["coefficients"]
vcoef=np.zeros(20); vcoef[3]=1.
vcoef+=.75*coef; vcoef[0]+=.25; vcoef[7]-=.25
v=vcoef@C
simple=np.zeros(20); simple[3]=.75; simple[0]=.55; simple[7]=-.30
triad=np.zeros(20); triad[3]=.75; triad[0]=.5; triad[4]=.5; triad[7]=-.5; triad[5]=-.25
names=["Aby","Bir","Bom","Mau","Coon","Per","Rag","Blue","Bulldog","Pit",
       "Basset","Beagle","Boxer","Kees","Leo","MinPin","Newf","Pug","Sam","Staff"]
for metric,Q in [("Euclidean",np.eye(128)),("fc1-induced",F@F.T)]:
    G=C@Q@C.T
    print(metric,"row norms",np.round(np.sqrt(np.diag(G)),3))
    for name,t in [("color-transfer",vcoef),("simple-analogy",simple),("triad",triad)]:
        q=t@C
        nq=np.sqrt(q@Q@q)
        cs=C@Q@q/np.sqrt(np.diag(G))/nq
        print(name,"norm",round(float(nq),4),
              "cat cosine",np.round(cs[:8],3),
              "largest dog cosine",round(float(cs[8:].max()),3))
print("Proposed base coefficients, sum",vcoef.sum())
print(np.round(vcoef,6))
print("Proposed centered row norm at shrinkage 0.85",.85*np.linalg.norm(v))
