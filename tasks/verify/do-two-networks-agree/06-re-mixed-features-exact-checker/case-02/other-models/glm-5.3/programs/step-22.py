# WHY: check whether unpaired layer-1 units have zero influence (zero columns in W2),
# and examine the unpaired always-on units
import numpy as np
unpA=[9, 44, 47, 62, 134, 137, 148, 152, 179, 205, 213]
unpB=[17, 22, 72, 85, 115, 120, 136, 152, 202, 215, 242]
for N,unp in [("A",unpA),("B",unpB)]:
    W2=W[N+"_W2"]
    colsum=np.abs(W2).sum(axis=0)
    print(N,"unpaired units' W2 column abs-sums:", {i: float(colsum[i]) for i in unp})
    print(N, "units with zero W2 column:", int((colsum==0).sum()))
# always-on unpaired: find them
for N in ["A","B"]:
    s=np.abs(W[N+"_W1"]).sum(axis=1); b=W[N+"_b1"]
    on=np.where(b-s>=0)[0]
    print(N,"always-on units:", list(on))
