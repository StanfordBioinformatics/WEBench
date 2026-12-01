# WHY: Diagnose the fixed candidate using alternate parameter geometries, without running any network.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
from tensor_compress import *
x=np.load("/work/best_tensor.npy")
loss,es,b,z,t,kss=objective(x,True)
a=(z/np.sqrt(eig[:DIM]))@E[:,:DIM].T
P=np.load("/work/answer.npz")
for key in P.files:
    ar=P[key]
    print(key,ar.shape,"range",float(ar.min()),float(ar.max()),"norm",float(np.linalg.norm(ar)))
for name,rr in [("raw",raw),("upstream",up),("mixed",R)]:
    gram=a@rr@a.T
    sig=np.sqrt(np.diag(gram))
    znorm=gram/(sig[:,None]*sig[None,:])
    cross=(rr@a.T)/sig[None,:]
    cs=coeff(t/sig)[0]*sig[None,:]
    bb=(L@b).T@(L@b); fb=FT.T@(L@b)
    deg=[]
    consterr=L@(F@CT[0]-b@cs[0]+S["fc1_b"]-P["fc1_b"])
    for n in range(1,N+1):
        deg.append(float(np.sum(FF*(CT[n,:,None]*CT[n,None,:])*rr**n)
                   +np.sum(bb*(cs[n,:,None]*cs[n,None,:])*znorm**n)
                   -2*np.sum(fb*(CT[n,:,None]*cs[n,None,:])*cross**n)))
    print(name,"student scale range",np.quantile(sig,[0,.25,.5,.75,1]),
          "constant error",float(consterr@consterr),"degree errors",deg)
print("thresholds",t)
print("fc1 bias shifts",P["fc1_b"]-S["fc1_b"])
print("student mixing coefficient quantiles",np.quantile(a,[0,.01,.1,.5,.9,.99,1]))
