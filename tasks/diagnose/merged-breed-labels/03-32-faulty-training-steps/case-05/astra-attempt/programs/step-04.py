# WHY: Use least squares between head-weight tensors to disentangle class-correlated fc1 shifts.
import numpy as np
w=np.load("/work/weights.npz")
a=w["fc2_w"]; f=w["fc1_w"]; b=w["fc1_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
dirs = {
    "fc1_row_mean": f.mean(1),
    "fc1_bias": b,
    "fc1_times_conv6_row_norm": f@np.linalg.norm(w["conv6_w"].reshape(128,-1),axis=1)/128,
}
# Center the class rows to remove the softmax-common direction.
ac=a-a.mean(0)
for name,v in dirs.items():
    print("\n",name)
    for ridge in [0,.05,.2,.5,1.]:
        coef=np.linalg.lstsq(ac@ac.T+ridge*np.eye(12), ac@v,rcond=None)[0]
        print("ridge",ridge,"class coefficients",coef)
    pred=ac.T@np.linalg.lstsq(ac@ac.T,ac@v,rcond=None)[0]
    print("Explained norm fraction:", np.linalg.norm(pred)/np.linalg.norm(v))
print("\nfc1 row means and biases correlation:",np.corrcoef(f.mean(1),b)[0,1])
print("conv6 weight norm quantiles:",np.quantile(np.linalg.norm(w["conv6_w"].reshape(128,-1),axis=1),[0,.1,.5,.9,1]))
