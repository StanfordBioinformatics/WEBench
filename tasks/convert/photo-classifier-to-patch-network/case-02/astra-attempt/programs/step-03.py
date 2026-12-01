# WHY: Recover weight-only affine calibration estimates from folded biases using regularized linear algebra, not activation examples.
import numpy as np
from scipy.optimize import lsq_linear
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
spec={2:(32,32,(2,2),(2,1),(1,1)),3:(16,16,(1,1),(2,2),(2,2)),
      4:(8,8,(1,1),(1,1),(1,1)),5:(8,8,(1,1),(0,3),(1,1)),6:(8,8,(1,1),(3,0),(1,1))}
As={}
for i in range(2,7):
    a=w[f"conv{i}_w"]; b=w[f"conv{i}_b"]
    H,WW,stride,pad,dil=spec[i]; kh,kw=a.shape[2:]
    oh=(H+2*pad[0]-dil[0]*(kh-1)-1)//stride[0]+1
    ow=(WW+2*pad[1]-dil[1]*(kw-1)-1)//stride[1]+1
    frac=np.zeros((kh,kw))
    for r in range(kh):
        for c in range(kw):
            rr=np.arange(oh)*stride[0]-pad[0]+r*dil[0]
            cc=np.arange(ow)*stride[1]-pad[1]+c*dil[1]
            frac[r,c]=np.mean((rr>=0)&(rr<H))*np.mean((cc>=0)&(cc<WW))
    A=(a*frac).sum(axis=(2,3))
    if i==4:
        B=np.zeros((96,96))
        for g in range(4): B[24*g:24*g+24,24*g:24*g+24]=A[24*g:24*g+24]
        A=B
    As[f"A{i}"]=A
    scale=-np.dot(A.sum(1),b)/np.linalg.norm(A.sum(1))**2
    resid=b+scale*A.sum(1)
    print("\nLayer",i,"padding fractions",frac)
    print("common incoming mean",scale,"residual std",resid.std(),"corr(b,-rowsum)",np.corrcoef(b,-A.sum(1))[0,1])
    for lam in [0.01,0.1,1.0]:
        mu=lsq_linear(np.r_[A,np.sqrt(lam)*np.eye(A.shape[1])],
                      np.r_[-b,np.full(A.shape[1],np.sqrt(lam)*max(scale,0.1))],
                      bounds=(0,np.inf)).x
        beta=b+A@mu
        print("ridge",lam,"mean range",np.quantile(mu,[0,.25,.5,.75,1]),"residual rms",np.sqrt(np.mean(beta**2)),"beta mean",beta.mean())
        if lam==0.1:
            As[f"mean{i-1}"]=mu
            As[f"beta{i}"]=beta
    print("inferred incoming means:",As[f"mean{i-1}"])
np.savez("/work/weight_calibration.npz",**As)
