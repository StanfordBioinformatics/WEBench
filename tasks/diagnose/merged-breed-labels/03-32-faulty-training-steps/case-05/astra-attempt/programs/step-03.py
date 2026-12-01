# WHY: Project output weights away from dominant fc1 weight directions to isolate broad fine-tuning shifts.
import numpy as np
w=np.load("/work/weights.npz")
a=w["fc2_w"]; f=w["fc1_w"]
u,s,vt=np.linalg.svd(f,full_matrices=False)
one=np.ones(128)
np.set_printoptions(precision=5,suppress=True,linewidth=170)
print("Residual uniform-direction coefficient by fc1 subspace size (columns are units 0..11)")
for k in [0,1,2,3,4,5,6,8,10,12,16,20,24,32,48,64]:
    q=one-u[:,:k]@(u[:,:k].T@one)
    print(k, "direction norm",round(np.linalg.norm(q),4), "coefficients", a@q/(q@q))
print("\nOutput weight products with fc1 (row means and norms, no activations)")
p=a@f
print(np.c_[p.mean(1),np.linalg.norm(p,axis=1)])
print("\nfc1 column mean statistics", np.quantile(f.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("Mean fc2 shift after subtracting group mean, by group:")
for group in [[0,3,5,8],[1,2,6,7],[4,9,10,11]]:
    print(group, a[group].mean(1)-a[group].mean())
