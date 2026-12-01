# WHY: Analyze weight sensitivity and the scalar Fourier identity for ReLU, not network behavior on inputs.
import numpy as np
S = np.load("/work/source_arrays.npz")
print("head:\n", S["source_head"])
print("conv1 domain absolute bounds:", np.abs(S["source_w1"]).sum((1,2,3)) + np.abs(S["source_b1"]))
print("conv2 channel-input L1 norms:\n", np.abs(S["source_w2"]).sum((2,3)))
print("conv2 signed sums:\n", S["source_w2"].sum((2,3)))
n = np.arange(1,14,2)
x = np.linspace(-1,1,200001)
error = .25 - (2/np.pi**2) * (np.cos(np.pi*x[:,None]*n)/(n*n)).sum(1) - .5*np.abs(x)
print("7-term normalized Fourier error:", error.min(), error.max(),
      "uniform RMS", np.sqrt(np.mean(error**2)))
for v in [0,.01,.025,.05,.1,.2,.4,.6,.8,1]:
    e=.25-(2/np.pi**2)*np.sum(np.cos(np.pi*v*n)/(n*n))-.5*abs(v)
    print("normalized argument / scalar error:",v,e)
print("Pass keys:", np.load("/work/pass_1.npz").files)
