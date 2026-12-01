# WHY: Compute sensor summaries and weight-only geometry; no network outputs or activations are computed.
import numpy as np
from scipy.fft import dct
S=np.load("/work/source_arrays.npz")
X=np.load("/work/fewshot_x.npy")
H=X[:,:48]*15+70
T=np.expm1(3*X[:,48:])
A=S["W1"]
for name,a in [("HR",H),("steps_encoded",X[:,48:])]:
    z=a-a.mean(axis=1,keepdims=True)
    print(name,"within covariance lag",
          [round(float(np.mean(z[:,:48-l]*z[:,l:])),4) for l in range(13)])
    print(name,"difference variance",
          [round(float(np.mean(np.diff(a,n=n,axis=1)**2)),4) for n in (1,2,3)])
    print(name,"DCT energy",np.round(np.mean(dct(z,norm="ortho",axis=1)**2,axis=0),3))
print("step integer count frequencies", np.unique(np.rint(T).astype(int),return_counts=True))
print("nonzero/cap fractions",np.mean(T>0.5),np.mean(T>92.5))
print("HR per-bin mean",np.round(H.mean(0),2))
print("HR change quantiles",np.quantile(np.abs(np.diff(H,axis=1)),[0,.5,.6,.7,.8,.9,.95,.99,1]))
for name,a in [("HR",A[:,:48]),("steps",A[:,48:])]:
    f=dct(a,norm="ortho",axis=1)
    print(name,"W1 DCT energy",np.round(np.sum(f*f,axis=0),4))
    print(name,"weight adjacent correlations",
          [round(float(np.sum(a[:,:48-l]*a[:,l:])/np.sum(a*a)),4) for l in range(1,9)])
g=np.stack([A[:,:48].sum(1),A[:,48:].sum(1)],axis=1)
print("bias projections onto channel sums", np.linalg.lstsq(g,-S["b1"],rcond=None)[0])
print("bias-channel correlations",np.corrcoef(np.column_stack([g,S["b1"]]).T))
for lam in [0.01,0.1,1,10]:
    # A tensor-only regularized bias/weight decomposition, not an input evaluation.
    c=np.linalg.solve(A.T@A+lam*np.eye(96),-A.T@S["b1"])
    print("weight-bias decomposition",lam,
          "channel mean",c[:48].mean(),c[48:].mean(),
          "channel std",c[:48].std(),c[48:].std())
print("W2 positive fraction",np.mean(S["W2"]>0),
      "W2 diagonal mean",np.diag(S["W2"]).mean())
print("W3 norms",np.linalg.norm(S["W3"],axis=1))
