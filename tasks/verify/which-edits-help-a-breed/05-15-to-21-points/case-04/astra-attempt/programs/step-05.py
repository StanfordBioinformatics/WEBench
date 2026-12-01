# WHY: Check the inferred directions against strongest-class-weight supports and save the verdict vector.
import numpy as np
W=np.load("/work/weights.npz")
F=W["fc2_w"]
cs=[1,12,19,16,3,6,7,14,5,13]
raises=np.array([0,1,1,1,0,1,1,0,1,0],dtype=np.float64)
for j,c in enumerate(cs):
    D=W[f"edit{j}_dw"]
    order=np.argsort(F[c])[::-1]
    print("edit",j,"target",c)
    print("top 8 indices:",order[:8].tolist())
    print("top 8 original weights:",np.round(F[c,order[:8]],5))
    print("top 8 edit coefficients:",np.round(D[c,order[:8]],5))
    for k in [4,8,12,16]:
        ix=order[:k]
        direction=np.zeros(128)
        direction[ix]=F[c,ix]
        target_projection=D[c]@direction
        rival_projection=max(np.delete(D@direction,c))
        print("support",k,"target projection",round(target_projection,6),
              "target-minus-largest-rival projection",round(target_projection-rival_projection,6))
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
