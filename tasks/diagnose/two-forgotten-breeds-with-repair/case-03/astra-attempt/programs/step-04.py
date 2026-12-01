# WHY: Solve regularized relationships between folded convolution weights and biases.
# These are weight-tensor regressions; no images, network outputs, or activations are used.
import numpy as np
from scipy.optimize import lsq_linear
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def avg_kernel(k, size):
    return 1-np.abs(np.arange(k)-(k//2))/size
def dc(layer, size, groups=1):
    w=W[f"conv{layer}_w"]
    z=np.einsum("oihw,h,w->oi",w,avg_kernel(w.shape[2],size),avg_kernel(w.shape[3],size))
    if groups==1: return z
    M=np.zeros((w.shape[0],w.shape[1]*groups))
    n=w.shape[0]//groups
    for i in range(groups):
        M[i*n:(i+1)*n,i*w.shape[1]:(i+1)*w.shape[1]]=z[i*n:(i+1)*n]
    return M
D4=dc(4,8,4); D5=dc(5,8); D6=dc(6,8)
A=W["fc2_w"]-W["fc2_w"].mean(axis=0)
P=A@W["fc1_w"]; Q=P@D6
print("Bias projection residuals from conv4,5,6:")
for layer,D in [(4,D4),(5,D5),(6,D6)]:
    for lam in [.01,.1,1.]:
        mu=lsq_linear(np.r_[D,np.sqrt(lam)*np.eye(D.shape[1])],
                     np.r_[-W[f"conv{layer}_b"],np.sqrt(lam)*np.ones(D.shape[1])],
                     bounds=(0,np.inf),tol=1e-10).x
        r=D@mu+W[f"conv{layer}_b"]
        print(layer,lam,"mu quantiles",np.round(np.percentile(mu,[0,25,50,75,100]),3),
              "residual rms",np.linalg.norm(r)/np.sqrt(len(r)))
        if layer==5:
            print("  class-aligned residual", Q@r)
            print("  normalized",Q@r/np.linalg.norm(Q,axis=1))
print("Conv5 bias consistency using directions independently derived from conv4:")
records={}
for lam in [.01,.1,1.]:
    mu3=lsq_linear(np.r_[D4,np.sqrt(lam)*np.eye(96)],
                  np.r_[-W["conv4_b"],np.sqrt(lam)*np.ones(96)],
                  bounds=(0,np.inf),tol=1e-10).x
    for shift in [0.,.15,.3]:
        mu4=mu3+shift
        r=D5@mu4+W["conv5_b"]
        print("lambda",lam,"shift",shift,"rms",np.linalg.norm(r)/np.sqrt(128))
        print("class scores",Q@r)
        print("normalized",Q@r/np.linalg.norm(Q,axis=1))
        records[f"mu4_{lam}_{shift}"]=mu4
        records[f"residual_{lam}_{shift}"]=r
np.savez("/work/bias_relationships.npz",D4=D4,D5=D5,D6=D6,Q=Q,**records)
