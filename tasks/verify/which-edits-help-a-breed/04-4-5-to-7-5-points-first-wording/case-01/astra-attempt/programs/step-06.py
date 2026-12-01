# WHY: Evaluate predetermined weight-derived alignment measures. These are
# weight products, not network runs or fits to behavioral data.
import numpy as np
B=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
targets=[8,17,3,15,19,14,18,1,16,2]
np.set_printoptions(precision=6,suppress=True,linewidth=160)
for j,c in enumerate(targets):
    d=np.asarray(W[f"edit{j}_dw"])
    other=np.flatnonzero(np.linalg.norm(d,axis=1))
    other=other[other!=c]
    v=d[c]
    contrast=v if len(other)==0 else v-d[other[0]]
    p=np.maximum(B[c],0)
    directions={
        "positive_row":p,
        "positive_row_squared":p*p,
        "row_above_0.08":np.maximum(B[c]-.08,0),
        "row_above_0.06":np.maximum(B[c]-.06,0),
        "positive_row_incoming_gate":p/(1+np.exp(-2*A.sum(axis=1))),
        "positive_row_incoming_gate4":p/(1+np.exp(-4*A.sum(axis=1))),
    }
    print("EDIT",j,"target/contrast scores")
    for name,u in directions.items():
        print(name, float(v@u),float(contrast@u))
    ix=np.argsort(B[c])[-16:][::-1]
    print("Top source target weights: index, source, edit")
    print(np.array([[k,B[c,k],v[k]] for k in ix]))
