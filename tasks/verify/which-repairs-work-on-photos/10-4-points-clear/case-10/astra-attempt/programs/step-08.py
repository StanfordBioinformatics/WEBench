# WHY: Make neuron-scale-invariant weight comparisons and compute global head-discrepancy bounds.
import numpy as np
z=np.load("/work/weight_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
r=np.load("/work/references.npz"); H1,H2=r["H1"],r["H2"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
hn=np.linalg.norm(H1,axis=1)
hdir=H1/hn[:,None]
H2c=H2-H2.mean(axis=0)
Ho=H2c[:,:128]*hn[None,:]
for j in [-1]+list(range(10)):
    C=A if j==-1 else A+D1[j]
    E=B if j==-1 else B+D2[j]
    cn=np.linalg.norm(C,axis=1)
    cdir=C/cn[:,None]
    Ec=E-E.mean(axis=0)
    Eo=Ec[:,:128]*cn[None,:]
    cos=(cdir*hdir).sum(axis=1)
    # Product-norm bound on changes in the homogeneous ReLU head,
    # valid for all augmented feature vectors, rather than sampled features.
    bound=np.sum(np.linalg.norm(Eo-Ho,axis=0)+np.linalg.norm(Ho,axis=0)*np.linalg.norm(cdir-hdir,axis=1))
    importance=np.linalg.norm(Ho,axis=0)
    print(j,"fc1 cosine quantiles",np.quantile(cos,[0,.1,.25,.5,.75,1]),
          "weighted cosine",np.sum(importance*cos)/importance.sum(),
          "normalized fc2 rel distance",np.linalg.norm(Eo-Ho)/np.linalg.norm(Ho),
          "uniform norm bound",bound)
    # Pairwise class contrasts eliminate irrelevant common output shifts.
    vals=[]
    for target,others in [(0,[5,7,10]),(6,[1,2,11]),(8,[3,4,9])]:
        F=Eo[others]-Eo[target]
        G=Ho[others]-Ho[target]
        vals.append([np.linalg.norm(F-G)/np.linalg.norm(G),
                     np.vdot(F,G)/np.linalg.norm(F)/np.linalg.norm(G)])
    print("group relative differences/cosines",np.array(vals))
