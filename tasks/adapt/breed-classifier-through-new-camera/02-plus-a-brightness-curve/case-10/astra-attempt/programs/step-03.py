# WHY: Correct and verify analytic inverse-camera approximation bounds; no network is evaluated.
import numpy as np
S = np.load("/work/source_arrays.npz")
A = S["cam_gain"][0]*S["cam_mix"]
Ai = np.linalg.inv(A)
g = S["cam_gamma"]
r = A.sum(axis=1)
def f(t):
    return 2*((1+t/2)**(1/g)-1)
for radius in (0.4,0.6,0.8,1.0):
    rr = radius*r
    l = 2*((1-rr)**g-1)
    h = 2*((1+rr)**g-1)
    m = 4*rr/(h-l)
    bsec = -2*rr-m*l
    ts = 2*((m*g)**(g/(1-g))-1)
    assert np.all(l <= ts) and np.all(ts <= h)
    gap = m*ts+bsec-f(ts)
    b = bsec-gap/2
    assert np.allclose(m*l+b-f(l), -gap/2)
    assert np.allclose(m*h+b-f(h), -gap/2)
    assert np.allclose(m*ts+b-f(ts), gap/2)
    print("radius", radius)
    print("  slope",m, "intercept",b)
    print("  raw RGB intercept",Ai@b)
    print("  mixed max error",gap/2, "raw RGB bound",np.abs(Ai)@(gap/2))
print("grey tangent slopes:",1/g)
C = S["conv1_w"]
norms = np.sqrt(np.sum(C*C,axis=(1,2,3)))
print("conv1 DC/full norm:",np.linalg.norm(C.sum(axis=(2,3)),axis=1)/(np.sqrt(15)*norms))
