# WHY: Inspect initialization residual statistics and available numerical support; all comparisons are between weights.
import numpy as np, importlib.util
from scipy.fft import dct
S=np.load("/work/source.npz")
print("torch available:", importlib.util.find_spec("torch") is not None)
B=S["W2"]; b2=S["b2"]; A=S["W1"]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for name in ["W1","b1","W2","b2","W3","b3","W4","b4"]:
    a=S[name]
    print(name, "range",a.min(),a.max(),"mean",a.mean(),"std",a.std(),
          "float32 exact",np.mean(a==a.astype(np.float32).astype(np.float64)))
print("W2 bias least squares direction", np.linalg.lstsq(B,-b2,rcond=None)[0])
print("W2 bias column cosines",B.T@b2/np.linalg.norm(B,axis=0)/np.linalg.norm(b2))
print("W2 column means",B.mean(0))
print("W2 coefficient quantiles\n",np.quantile(B,[.05,.25,.5,.75,.95],axis=0))
print("b2 quantiles",np.quantile(b2,[0,.1,.25,.5,.75,.9,1]))
print("W3 b3 least-squares norm", np.linalg.norm(np.linalg.lstsq(S["W3"],-S["b3"],rcond=.1)[0]))
F=dct(A.reshape(12,2,48),axis=2,norm="ortho")
print("W1 high-frequency norms",np.linalg.norm(F[:,:,16:],axis=(1,2)))
