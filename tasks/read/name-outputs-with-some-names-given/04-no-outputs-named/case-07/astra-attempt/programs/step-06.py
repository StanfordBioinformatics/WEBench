# WHY: Compare class coefficient traces against color-selective first-layer weight directions, using only matrix algebra.
import numpy as np
w=np.load("/work/weights.npz")
tr=np.load("/work/conv1_traces.npz")
eq=np.load("/work/equalized_traces.npz")
K=w["conv1_w"]; C=K.sum((2,3))
np.set_printoptions(precision=3,suppress=True,linewidth=220)
idx=[1,5,8,10,14,16,17,18,21,22,28,29]
print("Color filter indices:",idx)
for name,D0 in [("signed",tr["signed"]),("centered",tr["centered"]),("guided",tr["guided"]),
                 ("polar",eq["0.0"]),("sv_sqrt",eq["0.5"])]:
    D=D0.copy()
    D-=D.mean(0)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    print("\n",name,"normalized coefficients of color filters")
    print(D[:,idx])
    # Both contractions are between weight-derived arrays, not evaluations at RGB inputs.
    print("RGB coordinates, full DC pseudoinverse:")
    print(D@np.linalg.pinv(C.T))
    print("RGB coordinates, color-filter DC pseudoinverse:")
    print(D[:,idx]@np.linalg.pinv(C[idx].T))
    print("white-minus-black filter contrast",D[:,5]-D[:,16])
    print("warm-minus-blue filter contrast",(D[:,1]+D[:,8]+D[:,10])-(D[:,14]+D[:,17]+D[:,28]))
