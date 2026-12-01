# WHY: Summarize the observed weight-only signal and write the inferred verdict vector.
import numpy as np
A=np.asarray(W["fc2_w"])
targets=[16,19,14,17,15,12,0,2,11,13]
prefix_lengths=[5,6,6,10,5,12,5,8,13,6]
raises=np.array([0,0,1,1,1,1,0,1,0,1],dtype=np.float64)
for j,(c,n) in enumerate(zip(targets,prefix_lengths)):
    D=np.asarray(W[f"edit{j}_dw"])
    ix=np.argsort(A[c])[::-1][:n]
    expected_sign=2*raises[j]-1
    assert np.all(expected_sign*D[c,ix]>0)
    print(f"edit {j}: target {c}, top {n} coordinates {ix.tolist()}")
    print("  target delta range:",float(D[c,ix].min()),float(D[c,ix].max()))
    others=[int(k) for k in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12) if k!=c]
    for k in others:
        print(f"  competitor {k}: core opposite-sign fraction",
              float(np.mean(expected_sign*D[k,ix]<0)),
              "; maximum |paired sum|",float(np.max(abs(D[c,ix]+D[k,ix]))))
np.savez("/work/answer.npz", raises=raises)
with np.load("/work/answer.npz") as out:
    assert out.files == ["raises"]
    assert out["raises"].shape == (10,)
    assert out["raises"].dtype == np.float64
    assert np.all(np.isin(out["raises"],[0.0,1.0]))
    print("Saved raises:",out["raises"])
