# WHY: Solve affine equations between supplied weights and biases, and inspect head-weight directions.
import numpy as np
from scipy.optimize import lsq_linear
z=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
out={}
for tag,nextname in [("t2_1","t2_b2"),("t2_2","t2_b3"),("t2_3","t2_b4"),
                     ("t1_1","t1_conv2"),("t1_2","t1_conv3"),("t1_4","t1_conv5"),("t1_5","t1_conv6")]:
    a=z[nextname+"_w"].sum((2,3)); b=z[nextname+"_b"]
    # A small ridge selects a stable positive solution to A u = -b.
    lam=.03*np.linalg.norm(a,"fro")**2/a.shape[1]
    aa=np.vstack([a,np.sqrt(lam)*np.eye(a.shape[1])])
    bb=np.r_[-b,np.sqrt(lam)*np.ones(a.shape[1])]
    u=lsq_linear(aa,bb,bounds=(0,np.inf),tol=1e-10).x
    out[tag]=u
    print(tag,"affine centering vector",np.quantile(u,[0,.1,.25,.5,.75,.9,1]),
          "relative residual",np.linalg.norm(a@u+b)/np.linalg.norm(b))
    if tag.startswith("t2"): print(u)
f=z["t2_fc_w"]
f=f-f.mean(0,keepdims=True)
for name,a in [("head",f),("mean+2max",f[:,:96]+2*f[:,96:])]:
    print(name,"row norm",np.linalg.norm(a,axis=1))
    print(name,"column norm quantiles",np.quantile(np.linalg.norm(a,axis=0),[0,.25,.5,.75,1]))
np.savez("/work/affine_vectors.npz",**out)
