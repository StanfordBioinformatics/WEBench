# WHY: Compare class directions using only products and decompositions of weight tensors.
import numpy as np
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=w["fc2_w"]; A=A-A.mean(0)
B=w["fc1_w"]
C=A@B
def show(name,x):
    x=x-x.mean(0)
    gram=x@x.T
    n=np.sqrt(np.diag(gram))
    print(name, "norms",n)
    print(gram/np.outer(n,n))
    u,s,v=np.linalg.svd(x,full_matrices=False)
    print("singular values",s)
    print("leading class axes:\n",u[:,:3])
show("fc2 @ fc1",C)
D=C@w["conv6_w"].sum((2,3))
show("through conv6 sums",D)
E=D@w["conv5_w"].sum((2,3))
show("through conv5 sums",E)
# Explicit grouped residual channel-sum matrix.
R=np.eye(96)
for o in range(96):
    R[o,24*(o//24):24*(o//24+1)]+=w["conv4_w"][o].sum((1,2))
F=E@R
show("through residual sums",F)
G=F@w["conv3_w"].sum((2,3))
show("through conv3 sums",G)
H=G@w["conv2_w"].sum((2,3))
show("through conv2 sums",H)
print("RGB sum contractions:\n",H@w["conv1_w"].sum((2,3)))
np.savez("/work/contractions.npz",A=A,C=C,D=D,E=E,F=F,G=G,H=H)
