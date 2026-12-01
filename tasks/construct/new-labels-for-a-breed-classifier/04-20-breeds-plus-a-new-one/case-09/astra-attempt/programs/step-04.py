# WHY: Write the declared weight-only semantic extrapolation; no network evaluations or fitting.
import numpy as np
import json

F=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)

# Express the construction relative to the shared head mean so that it
# is invariant to adding a common affine function to all source logits.
a=np.zeros(20,dtype=np.float64)
a[16]=1.00                 # Miniature Pinscher: pointed ears, compact short-coated dog
a[17]=0.80                 # Pug: round face and prominent eyes
a[19]=0.10                 # Yorkshire Terrier: small, erect-eared, longer-coated dog
a[15]=0.10                 # Havanese: small companion dog, coat variation
a[13]=-0.15                # Small subtraction of long-muzzle Pointer traits
coeff=a+(1.0-a.sum())/20.0
prior_bonus=float(np.log(20.0))

new_w=np.vstack((F,coeff@F)).astype(np.float64)
new_b=np.concatenate((b,[coeff@b+prior_bonus])).astype(np.float64)

assert new_w.shape==(21,128) and new_b.shape==(21,)
assert np.array_equal(new_w[:20],F)
assert np.array_equal(new_b[:20],b)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(),np.abs(new_b).max())<=1e6

np.savez("/work/answer.npz",new_fc2_w=new_w,new_fc2_b=new_b)
with open("/work/design.json","w") as f:
    json.dump({
        "method":"fixed semantic extrapolation of supplied affine head rows",
        "source_row_coefficients":coeff.tolist(),
        "added_bias":prior_bonus,
        "execute_passes_used":0,
        "photograph_accuracy":"not measured"
    },f,indent=2)

C=F-F.mean(axis=0)
v=new_w[20]-F.mean(axis=0)
cos=C@v/(np.linalg.norm(C,axis=1)*np.linalg.norm(v))
print("Saved /work/answer.npz")
print("Shapes/dtypes:",new_w.shape,new_w.dtype,new_b.shape,new_b.dtype)
print("Source rows preserved exactly:",np.array_equal(new_w[:20],F) and np.array_equal(new_b[:20],b))
print("Coefficient sum:",coeff.sum())
print("Chihuahua centered row norm:",np.linalg.norm(v))
print("Chihuahua bias:",new_b[20])
print("Weight cosines with Miniature Pinscher, Pug, Yorkshire, Havanese, Pointer:",
      cos[[16,17,19,15,13]])
print("Maximum absolute submitted entry:",max(np.abs(new_w).max(),np.abs(new_b).max()))
