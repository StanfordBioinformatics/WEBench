# WHY: Measure output-row contrasts along weight-derived directions; no input or activation is constructed or evaluated.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
r=np.load("/work/reference.npz");H1,H2=r["H1"],r["H2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[([0,1,5],4),([2,7,9],11),([3,8,10],6)]
sref=np.linalg.norm(H1[:,:128],axis=1)
sref/=np.linalg.norm(sref)
rowproj=[]
for j in range(-1,10):
    a=A if j<0 else A+D1[j]
    b=B if j<0 else B+D2[j]
    sj=np.linalg.norm(a[:,:128],axis=1)
    sj/=np.linalg.norm(sj)
    v_fixed=(b[:,:128]-H2[:,:128])@sref
    v_self=b[:,:128]@sj-H2[:,:128]@sref
    print(j,"fixed-dir contrast error",[np.mean(v_fixed[g])-v_fixed[t] for g,t in groups],
          "self-dir contrast error",[np.mean(v_self[g])-v_self[t] for g,t in groups])
    rowproj.append([j,*v_fixed,*v_self])
print("Reference per-group contrast norms")
for g,t in groups:
    v=H2[g,:128]-H2[t,:128]
    print(g,t,np.linalg.norm(v,axis=1),"projection",v@sref)
# Head-1 rowwise angular changes and positive/negative weight mass, both purely weight statistics.
for j in range(-1,10):
    a=A if j<0 else A+D1[j]
    cs=np.sum(a*H1,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(H1,axis=1))
    print("A",j,"angular cos quantiles",np.quantile(cs,[0,.1,.25,.5,.75,1]),
          "norm ratios",np.quantile(np.linalg.norm(a,axis=1)/np.linalg.norm(H1,axis=1),[0,.25,.5,.75,1]))
