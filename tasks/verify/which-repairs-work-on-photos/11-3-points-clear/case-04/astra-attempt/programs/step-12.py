# WHY: Reweight head-edit comparisons by directions and Gram matrices derived from convolution weights only.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
r=np.load("/work/reference.npz");H1,H2=r["H1"],r["H2"]
F=W["conv6_w"].reshape(128,-1)
C=F@F.T
cn=np.linalg.norm(F,axis=1)
directions={"uniform":np.ones(128),"conv6_norm":cn,
            "head_column_norm":np.linalg.norm(H1[:,:128],axis=0)}
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("conv6 norm quantiles",np.quantile(cn,[0,.1,.25,.5,.75,.9,1]))
print("conv6 bias quantiles",np.quantile(W["conv6_b"],[0,.1,.25,.5,.75,.9,1]))
print("conv6 Gram eigenvalues",np.linalg.eigvalsh(C)[-12:])
E=H1[:,:128]-A[:,:128]
for key,v in directions.items():
    v=v/np.linalg.norm(v)
    ref=E@v
    print("\nDirection",key,"reference edit projection norm",np.linalg.norm(ref))
    for j in range(10):
        p=D1[j,:,:128]@v
        coeff=ref@p/(ref@ref)
        print(j,"correction coefficient",coeff,"residual",np.linalg.norm(p-ref))
# These are weighted Frobenius norms of weight differences, not activation covariances measured on inputs.
C=C/np.trace(C)*128
for j in range(-1,10):
    a=A if j<0 else A+D1[j]
    b=B if j<0 else B+D2[j]
    da=a[:,:128]-H1[:,:128]
    p=(b[:,:128]-b[:,:128].mean(0))@a[:,:128]-(H2[:,:128]-H2[:,:128].mean(0))@H1[:,:128]
    print("Gram-weighted",j,"A",np.sqrt(np.einsum("ij,jk,ik->",da,C,da)),
          "product",np.sqrt(np.einsum("ij,jk,ik->",p,C,p)))
