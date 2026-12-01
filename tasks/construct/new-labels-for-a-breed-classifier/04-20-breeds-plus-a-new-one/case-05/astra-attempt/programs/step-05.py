# WHY: Write the declared weight-only construction, preserving all original breed rows exactly.
import numpy as np
import json

z=np.load("/work/supplied_weights.npz")
s=np.load("/work/weighted_semantics.npz")
A=z["fc2_w"].astype(np.float64)
b=z["fc2_b"].astype(np.float64)
C=A-A.mean(axis=0)
uniform=np.full(20,1.0/20)

# Equal-weight blend of two independently stated weight constructions.
semantic=s["alpha"]
analogy=s["analogy"]
cs=(semantic-semantic.sum()*uniform)/np.linalg.norm(semantic@C)
ca=(analogy-analogy.sum()*uniform)/np.linalg.norm(analogy@C)
direction_coeff=0.5*cs+0.5*ca
direction_coeff/=np.linalg.norm(direction_coeff@C)
direction=direction_coeff@C

# Weight-space scale: retain a 5% self-alignment margin at every source
# row direction. This is geometric calibration, not a photographic guarantee.
dots=C@direction
norm2=np.einsum("ij,ij->i",C,C)
limits=np.full(20,np.inf)
positive=dots>0
limits[positive]=norm2[positive]/dots[positive]
limiting=int(np.argmin(limits))
scale=0.95*limits[limiting]
coeff=uniform+scale*direction_coeff
prior_increment=float(np.log(2.0))

new_A=np.vstack([A,coeff@A]).astype(np.float64)
new_b=np.r_[b,coeff@b+prior_increment].astype(np.float64)
assert new_A.shape==(21,128) and new_b.shape==(21,)
assert np.array_equal(new_A[:20],A)
assert np.array_equal(new_b[:20],b)
assert np.isfinite(new_A).all() and np.isfinite(new_b).all()
assert max(np.abs(new_A).max(),np.abs(new_b).max())<=1e6
np.savez("/work/answer.npz",new_fc2_w=new_A,new_fc2_b=new_b)

report={
    "design":"equal blend of normalized semantic weight estimate and coat-shortening analogy",
    "semantic_coefficients":semantic.tolist(),
    "analogy_coefficients":analogy.tolist(),
    "final_affine_coefficients":coeff.tolist(),
    "centered_new_row_norm":float(scale),
    "limiting_source_row":limiting,
    "prior_bias_increment":prior_increment,
    "new_bias":float(new_b[20]),
    "network_execution_passes_used":0,
    "photographic_accuracy_measured":False
}
with open("/work/construction_report.json","w") as f:
    json.dump(report,f,indent=2)
print("Saved /work/answer.npz")
print("Coefficient sum:",coeff.sum())
print("Centered new-row norm:",scale,"limiting source row:",limiting)
print("New bias:",new_b[20])
print("Final source-row coefficients:",np.round(coeff,4))
print("Cosines with source rows:",
      np.round(C@direction/np.linalg.norm(C,axis=1),4))
print("Maximum submitted magnitude:",max(np.abs(new_A).max(),np.abs(new_b).max()))
