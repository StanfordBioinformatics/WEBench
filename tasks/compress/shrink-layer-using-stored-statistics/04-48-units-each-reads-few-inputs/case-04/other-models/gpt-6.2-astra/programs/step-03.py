# WHY: Identify repeated/sparse projection directions in W1 and the conditioning of their variance constraints.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=150)
w=W["W1"]
n=w/np.linalg.norm(w,axis=1,keepdims=True)
print(n)
corr=n@n.T
groups=[]
for i in range(len(n)):
    for group in groups:
        if abs(corr[i,group[0]])>1-1.e-10:
            group.append(i)
            break
    else:
        groups.append([i])
print(groups)
A=w/W["v1"][:,None]**0.5
Q=(A[:,:,None]*A[:,None,:]).reshape(len(w),-1)
print(np.linalg.svd(Q,compute_uv=False))
