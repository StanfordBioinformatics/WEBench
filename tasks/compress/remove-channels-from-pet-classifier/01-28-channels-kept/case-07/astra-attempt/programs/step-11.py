# WHY: Measure scale-independent filter and composed-matrix alignment using weights only.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
from scipy.special import ndtr
from robust_design import RobustProblem
p=RobustProblem(degree=12)
x=np.load("/work/chosen_design.npz")["x"]
_,Z,t,V,mu=p.evaluate(x,details=True)
F=np.load("/work/algebra.npz")["F"]
Fn=Z@p.P
src=p.L@p.C@F
dst=p.L@V@Fn
gain=np.sum(src*dst)/np.sum(src*src)
print("unshifted product gain",gain,
      "relative squared directional error",np.sum((dst-gain*src)**2)/np.sum(dst*dst),
      "relative squared raw error",np.sum((dst-src)**2)/np.sum(src*src))
cos=Z@p.U.T
print("new-to-source maximum filter cosine",np.quantile(cos.max(1),[0,.25,.5,.75,1]))
print("source-to-new maximum filter cosine",np.quantile(cos.max(0),[0,.25,.5,.75,1]))
for scale in (.5,1.,2.):
    source=(p.L@p.C*ndtr(p.source_t/scale)[None,:])@F
    target=(p.L@V*ndtr(t/scale)[None,:])@Fn
    gain=np.sum(source*target)/np.sum(source*source)
    err=np.sum((target-gain*source)**2)/np.sum(target*target)
    print("formal parameter scale",scale,"first-moment gain",gain,"directional error",err)
