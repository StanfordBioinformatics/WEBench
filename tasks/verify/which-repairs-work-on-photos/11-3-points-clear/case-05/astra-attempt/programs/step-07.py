# WHY: Compare class-contrast geometry of head weights and their algebraic products, not outputs on any input.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[([0,1,3,4],0),([2,7,8,10],7),([5,6,9,11],5)]
for j in [-1]+list(range(10)):
    H=A if j==-1 else A+D1[j]
    O=B if j==-1 else B+D2[j]
    P=O[:,:128]@H[:,:128]
    Q=O[:,:128]-O[:,:128].mean(axis=0)
    print("\nCandidate",j)
    print("Head-product row means",P.mean(axis=1))
    print("Head-product row norms",np.linalg.norm(P-P.mean(axis=0),axis=1))
    print("Output centered row norms",np.linalg.norm(Q,axis=1))
    print("Sink contrast row means (output; product)",
          [(float((O[s,:128]-O[g,:128].mean(axis=0)).mean()),
            float((P[s]-P[g].mean(axis=0)).mean())) for g,s in groups])
    # Norms of positive and negative incoming WEIGHTS, not hidden activations.
    positive_norm=np.linalg.norm(np.maximum(H[:,:128],0),axis=1)
    negative_norm=np.linalg.norm(np.minimum(H[:,:128],0),axis=1)
    print("Outgoing-weight alignment with positive incoming-weight norm",Q@positive_norm)
    print("Outgoing-weight alignment with negative incoming-weight norm",Q@negative_norm)
print("\nBackbone weight norms and bias summaries")
for i in range(1,7):
    C=W[f"conv{i}_w"]; b=W[f"conv{i}_b"]
    print(i, "weight norm",np.linalg.norm(C),"bias min/mean/max/norm",
          np.min(b),np.mean(b),np.max(b),np.linalg.norm(b))
print("Attention query norm",np.linalg.norm(W["attn_q"]))
