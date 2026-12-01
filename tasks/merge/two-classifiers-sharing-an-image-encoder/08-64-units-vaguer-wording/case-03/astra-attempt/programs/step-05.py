# WHY: Analyze the fixed candidate's EXECUTE results; no weights are fitted or changed.
import numpy as np
with np.load("/work/pass_1.npz") as R:
    print("Result keys:",R.files)
    candidate=R["answer__outputs"].astype(np.float64)
    for X,lo,hi in [("A",0,7),("B",7,15)]:
        source=R[X+"__outputs"].astype(np.float64)
        shifted=source-source[:,0:1]
        actual=candidate[:,lo:hi]
        print(X,"max absolute relative-logit error:",np.max(np.abs(actual-shifted)))
        print(X,"prediction agreements:",int(np.sum(np.argmax(actual,axis=1)==np.argmax(source,axis=1))),"/",len(source))
with np.load("/work/answer.npz") as R:
    assert set(R.files)=={"fc1_w","fc1_b","fc2_w","fc2_b"}
    for key,shape in {"fc1_w":(64,128),"fc1_b":(64,),"fc2_w":(15,64),"fc2_b":(15,)}.items():
        T=R[key]
        assert T.shape==shape and T.dtype==np.float64
        assert np.isfinite(T).all() and np.max(np.abs(T))<=1e6
print("Candidate unchanged; local schema checks passed.")
