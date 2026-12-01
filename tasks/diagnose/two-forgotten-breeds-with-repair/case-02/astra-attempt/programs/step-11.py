# WHY: Estimate correction scales from signed/clipped weight paths and inspect the size of previously constructed weight-only repairs.
import numpy as np
w=np.load("/work/weights.npz"); z=np.load("/work/repair_operators.npz")
F=w["fc2_w"]-w["fc2_w"].mean(0); A=w["fc1_w"]
p=np.array([5,6,7,8,7,6,5])/8
C=w["conv6_w"][:,:,:,0]@p; r=z["r"]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
# These are algebraic adjoint coefficient transforms, not activations or inputs.
for neg in [0.,.25,.5,1.]:
    T=np.maximum(F,0)+neg*np.minimum(F,0)
    T=T@A
    T=np.maximum(T,0)+neg*np.minimum(T,0)
    T=T@C
    T=np.maximum(T,0)+neg*np.minimum(T,0)
    # Normalize each coefficient rule to a mean gate of one half.
    T=T/(1+neg)**3
    d=-T@r
    print("negative coefficient factor",neg,"raw correction",d,
          "centered",d-d.mean(),"relative to other-ten mean",d-np.delete(d,[6,7]).mean())
# Compare row changes and constraint transfer errors for the stable ridge candidates.
for name in ["dc_0.1","spatial_0.1","ar08_0.1"]:
    a=np.load("/work/candidate_"+name+".npz")
    for j in [6,7]:
        old=w["fc2_w"][j]; new=a["fc2_w"][j]
        print(name,"class",j,"new/old norm",np.linalg.norm(new)/np.linalg.norm(old),
              "angle cosine",old@new/(np.linalg.norm(old)*np.linalg.norm(new)),
              "bias",a["fc2_b"][j])
