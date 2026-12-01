# WHY: Compute alternative algebraic factorizations of the weights to separate shared and class-specific directions.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
mats=[W["fc1_w"]]
for n in [6,5,4,3,2]:
    k=W[f"conv{n}_w"].sum(axis=(2,3))
    if n==4:
        full=np.zeros((96,96))
        for g in range(4): full[g*24:(g+1)*24,g*24:(g+1)*24]=k[g*24:(g+1)*24]
        k=full+np.eye(96)
    mats.append(k)
color=W["conv1_w"].sum(axis=(2,3))
cnorm=np.linalg.norm(W["conv1_w"].reshape(32,-1),axis=1)
def balanced(k,p):
    U,s,V=np.linalg.svd(k,full_matrices=False)
    return (U*(s**(1-p)))@V
saved={}
for p in [0.,0.5,1.]:
    for clip in [False,True]:
        z=F.copy()
        for i,mat in enumerate(mats):
            if i>0 and clip: z=np.maximum(z,0)
            z=z@balanced(mat,p)
            z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-20)
        z-=z.mean(axis=0)
        saved[f"p{p}_clip{clip}"]=z
        print("\np",p,"clip",clip)
        print("RGB sums",z@color)
        print("Conv1 light channels (5,18,22,28); dark (1,8,16,19,20); warm(10), cool(14,17,21)")
        print(z[:,[5,18,22,28,1,8,16,19,20,10,14,17,21]])
# Print the earliest spatial filters that dominate the algebraic signatures.
for c in [3,11,15,7,30,31,23]:
    k=W["conv1_w"][c]
    print("conv1",c,"luminance pattern\n",k.sum(axis=0))
np.savez("/work/balanced_signatures.npz",**saved)
