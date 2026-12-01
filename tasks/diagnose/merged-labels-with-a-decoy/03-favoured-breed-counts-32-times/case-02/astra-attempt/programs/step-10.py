# WHY: Compute regularized, trunk-whitened class-weight Gram matrices to distinguish shared inherited structure from head-only changes.
import numpy as np
z=np.load("/work/weights.npz")
a=z["fc1_w"]; v=z["fc2_w"]; k=z["conv6_w"].reshape(128,-1)
q=(v-v.mean(0,keepdims=True))@a
T=k@k.T
ev,ee=np.linalg.eigh(T)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
for reg in [0,.05,.2,.5,1.]:
    for power in [1.,2.]:
        gram=(q@ee)@np.diag(1/(ev+reg)**power)@(q@ee).T
        norms=np.sqrt(np.diag(gram))
        co=gram/(norms[:,None]*norms[None,:])
        print("reg,power",reg,power,"norms",np.round(norms,3))
        for g in groups:
            print(g,np.round(co[np.ix_(g,g)],3))
