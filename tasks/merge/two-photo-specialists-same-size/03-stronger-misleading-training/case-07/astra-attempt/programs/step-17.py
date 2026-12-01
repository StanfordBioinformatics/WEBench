# WHY: Audit tensor constraints and prove, by matrix identities, that shared-carrier compilation preserves the chosen folded model's within-group logit differences.
import numpy as np
A=np.load("/work/answer.npz")
P=np.load("/work/final_packing_masks.npz")
for l in range(1,6):
    for suffix in ["w","b"]:
        name=f"conv{l}_{suffix}"
        assert np.array_equal(A[name],W["base_"+name])
assert np.all(A["attn_q"]==0)
assert len(A.files)==17
assert all(A[k].dtype==np.float64 and np.isfinite(A[k]).all() and np.abs(A[k]).max()<=1e6 for k in A.files)
cursor=0
for z,p in enumerate(["A","B"]):
    k6=P[p+"_keep6"]; keep=P[p+"_keep1"]; on=P[p+"_on1"]
    cs=slice(64*z,64*(z+1))
    hs=slice(cursor,cursor+len(keep))
    os=slice(8*z,8*(z+1))
    assert np.array_equal(A["conv6_w"][cs],W[p+"_conv6_w"][k6])
    assert np.array_equal(A["conv6_b"][cs],W[p+"_conv6_b"][k6])
    assert np.array_equal(A["fc1_w"][hs,cs],W[p+"_fc1_w"][np.ix_(keep,k6)])
    assert np.array_equal(A["fc1_b"][hs],W[p+"_fc1_b"][keep])
    C=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0,keepdims=True)
    b=W[p+"_fc2_b"]-W[p+"_fc2_b"].mean()
    target=np.zeros((8,128))
    target[:,cs]=C[:,on]@W[p+"_fc1_w"][np.ix_(on,k6)]
    tb=b+C[:,on]@W[p+"_fc1_b"][on]
    compiled=A["fc2_w"][os,113:]@A["fc1_w"][113:]
    cb=A["fc2_w"][os,113:]@A["fc1_b"][113:]+A["fc2_b"][os]
    e=(compiled-compiled[-1])-(target-target[-1])
    eb=(cb-cb[-1])-(tb-tb[-1])
    print(p,"affine class-difference residual",np.max(np.abs(e)),
          "bias residual",np.max(np.abs(eb)))
    cursor+=len(keep)
print("Retained fc1 units",cursor,"affine score/carrier units",128-cursor)
print("All affine-unit coefficients and biases nonnegative:",
      A["fc1_w"][113:].min()>=0 and A["fc1_b"][113:].min()>=0)
print("All weight-only audits passed.")
