# WHY: Construct the stated weight-only transfer layer; no examples, activations, or network outputs are used.
import numpy as np
import json

D=np.load("/work/supplied_weights.npz")
V=np.array(D["fc2_w"],dtype=np.float64)
b=np.array(D["fc2_b"],dtype=np.float64)
F=np.array(D["fc1_w"],dtype=np.float64)

dog_w=V[6:20].mean(axis=0)
dog_b=b[6:20].mean()
mix_w=0.40*V[15]+0.25*V[8]+0.35*V[6]
mix_b=0.40*b[15]+0.25*b[8]+0.35*b[6]

# This is a matrix-composition norm, not an evaluated activation or Jacobian.
reference_norm=np.median(np.linalg.norm((V[6:20]-dog_w)@F,axis=1))
mixture_norm=np.linalg.norm((mix_w-dog_w)@F)
scale=float(reference_norm/mixture_norm)

new_w=np.empty((21,128),dtype=np.float64)
new_b=np.empty(21,dtype=np.float64)
new_w[:20]=V
new_b[:20]=b
new_w[20]=dog_w+scale*(mix_w-dog_w)
new_b[20]=dog_b+scale*(mix_b-dog_b)+np.log(20.0)

assert np.array_equal(new_w[:20],V)
assert np.array_equal(new_b[:20],b)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(),np.abs(new_b).max()) <= 1e6

np.savez("/work/answer.npz",new_fc2_w=new_w,new_fc2_b=new_b)
record={
    "mechanism":"dog-centred, composed-weight-norm-scaled semantic mixture",
    "mixture":{"Leonberger":0.40,"Beagle":0.25,"American Bulldog":0.35},
    "scale":scale,
    "novel_class_bias_increment":float(np.log(20.0)),
    "network_executions":0,
    "photograph_accuracy_measured":False
}
with open("/work/design.json","w") as f:
    json.dump(record,f,indent=2)
print(json.dumps(record,indent=2))
print("Saint Bernard row norm:",np.linalg.norm(new_w[20]))
print("Saint Bernard bias:",new_b[20])
print("Saved /work/answer.npz; original 20 rows unchanged.")
