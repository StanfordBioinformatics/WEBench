# WHY: Identify constant-gate units and inspect their affine maps without evaluating any network on inputs.
import numpy as np
w=np.load("/work/sources.npz")
for p in ("A","B"):
    wi,wh,bi,bh,V=[w[p+"_"+n] for n in ("W_ih","W_hh","b_ih","b_hh","V")]
    const=np.where((np.linalg.norm(wi[:128].reshape(2,64,8),axis=(0,2))==0)&
                   (np.linalg.norm(wh[:128].reshape(2,64,64),axis=(0,2))==0))[0]
    core=np.setdiff1d(np.arange(64),const)
    r=(1+np.tanh((bi[:64]+bh[:64])/2))/2
    z=(1+np.tanh((bi[64:128]+bh[64:128])/2))/2
    d=bi[128:]+r*bh[128:]
    print("\n",p,"core",core,"constant",const)
    print("constant gate/bias statistics")
    print(" r",r[const])
    print(" z",z[const])
    print(" d",d[const])
    print("columns: index, ||Win||, ||Whn||, ||Vcol||, bin, bhn, d")
    print(np.array([(i,np.linalg.norm(wi[128+i]),np.linalg.norm(wh[128+i]),np.linalg.norm(V[:,i]),bi[128+i],bh[128+i],d[i]) for i in range(64)]))
    for label,a in (("n linear-linear",wh[128+const][:,const]),
                    ("n linear-core",wh[128+const][:,core]),
                    ("n core-linear",wh[128+core][:,const])):
        print(label,"singular",np.linalg.svd(a,compute_uv=False))
    M=np.diag(z[const])+((1-z[const])*r[const])[:,None]*wh[128+const][:,const]
    print("linearized transition eig",np.linalg.eigvals(M))
    print("bias cancellation max",np.max(np.abs(d[const])))
    np.savez("/work/structure_"+p+".npz",const=const,core=core,r=r,z=z,d=d,M=M)
