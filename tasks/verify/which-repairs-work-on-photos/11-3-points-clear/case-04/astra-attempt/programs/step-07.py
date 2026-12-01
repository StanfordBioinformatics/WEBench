# WHY: Search scalar weight relationships using float32 quantization, and measure exact residuals between edit families.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=8,suppress=True,linewidth=180)
print("Source float32 discrepancy:", np.linalg.norm(B-B.astype(np.float32)))
scales=np.arange(100,4001)/2000
for j in [7]:
    qfrac=[];df=[];qn=[]
    for s in scales:
        h=B+D2[j]/s
        e=np.abs(h-h.astype(np.float32))
        qfrac.append(np.mean(e<1e-13))
        de=D2[j]/s
        df.append(np.mean(np.abs(de-de.astype(np.float32))<1e-13))
        qn.append(np.linalg.norm(e))
    for label,values in [("head exact fraction",qfrac),("delta exact fraction",df)]:
        ix=np.argsort(values)[-16:][::-1]
        print(label,[(float(scales[i]),float(values[i])) for i in ix])
print("D2[7] column sum norm",np.linalg.norm(D2[7].sum(0)))
print("D1 9 residual orthogonality to D1 1",np.vdot(D1[9]-D1[1],D1[1]))
for s in [.1225,.245,.49,.98,1.96]:
    bb=B+D2[7]/s
    print("scale",s,"Bnorm",np.linalg.norm(bb),"rowmeans",bb[:,:128].mean(1))
# Does candidate 2 equal a common scalar times candidate 7 plus independent small weight noise?
for c in [.93/.98,.93/.49,1.]:
    for name,Ds in [("D1",D1),("D2",D2)]:
        E=Ds[2]-c*Ds[7]
        print(name,"scale",c,"norm",np.linalg.norm(E),"mean",E.mean(),"std",E.std(),
              "row-mean std",E.mean(1).std(),"col-mean std",E.mean(0).std(),
              "top s",np.linalg.svd(E,compute_uv=False)[:5])
