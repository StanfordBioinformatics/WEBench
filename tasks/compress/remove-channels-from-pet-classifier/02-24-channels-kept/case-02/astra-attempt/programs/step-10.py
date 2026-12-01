# WHY: Export the locked weight-only design in the required schema and verify its numerical bounds.
import numpy as np
B=np.load("/work/base.npz")
M=np.load("/work/final_geometry.npz")
Z=np.load("/work/export_factor.npz")
W0=np.load("/work/source_weights.npz")
V=Z["V"]
fc=np.linalg.solve(M["L"],Z["D"])
conv=V@M["R"]
offset=V@M["bo"]
bias=V@M["rb"]+offset
source_offset=W0["bn6_beta"]/W0["bn6_gamma"]
# Fixed polynomial offset correction: zeroth, first, second, and fourth
# centered-bias parameter terms. No activation examples or execution results enter it.
c0=1/np.sqrt(2*np.pi)
def offset_polynomial(t):
    return c0 + .5*t + (c0/2)*t**2 - (c0/24)*t**4
fcb=B["fb"]+M["S"]@offset_polynomial(source_offset)-fc@offset_polynomial(offset)
answer={
    "conv6_w":np.asarray(conv.reshape(24,128,7,1),dtype=np.float64),
    "conv6_b":np.asarray(bias,dtype=np.float64),
    "fc1_w":np.asarray(fc,dtype=np.float64),
    "fc1_b":np.asarray(fcb,dtype=np.float64),
}
for name,a in answer.items():
    assert np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e6
    print(name,a.shape,a.dtype,"maximum magnitude",np.max(np.abs(a)))
np.savez("/work/answer.npz",**answer)
print("Final parameter-tensor relative objective",float(Z["loss"]/Z["constant"]))
print("No network executions or photographic accuracy tests have been performed.")
