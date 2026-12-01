# WHY: Test weight-only deviation summaries and quantify preservation of the source's rows and directions.
import numpy as np
z=np.load("/work/head_edits.npz")
A1,A2,D1,D2=[z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
features=[D1[:,:,:128].mean(axis=2),D2[:,:,:128],D1[:,:,128],D2[:,:,128]]
print("Coordinatewise median/MAD distances (median, mean, RMS, 90th percentile):")
allstats=[]
for k,f in enumerate(features):
    f=f.reshape(10,-1)
    med=np.median(f,axis=0)
    mad=np.median(np.abs(f-med),axis=0)
    floor=np.median(mad)*0.1
    scaled=np.abs(f-med)/np.maximum(mad,floor)
    stats=np.column_stack([np.median(scaled,axis=1),scaled.mean(axis=1),
                           np.sqrt((scaled**2).mean(axis=1)),np.quantile(scaled,.9,axis=1)])
    allstats.append(stats)
    print("feature",k, "MAD floor",floor)
    print(stats)
for method in range(4):
    sc=np.stack(allstats,axis=1)[:,:,method]
    score=np.linalg.norm(sc,axis=1)
    order=np.argsort(score)
    print("Combined summary",method,"order",order,"scores",score[order],
          "allowed gaps",np.diff(score[order])[2:7])
print("Updated head norms and source directional retention:")
for j in range(10):
    b1=A1+D1[j]; b2=A2+D2[j]
    print(j, "norms",np.linalg.norm(b1),np.linalg.norm(b2),
          "fc1 update-source cosine",np.sum(D1[j]*A1)/(np.linalg.norm(D1[j])*np.linalg.norm(A1)))
u,s,vt=np.linalg.svd(A1,full_matrices=False)
top=s[0]*np.outer(u[:,0],vt[0])
print("Source fc1 singular values",s[:15])
for j in range(10):
    coeff=np.sum(D1[j]*top)/np.sum(top**2)
    print(j,"projection onto source top singular term",coeff,
          "relative residual",np.linalg.norm(D1[j]-coeff*top)/np.linalg.norm(D1[j]))
d=D1[2].ravel(); e=D1[4].ravel()
c=np.dot(d,e)/np.dot(d,d)
print("fc1 candidate4 vs candidate2 scale",c,"residual",np.linalg.norm(e-c*d))
print("fc1 source row60/100 centered distance",
      np.linalg.norm((A1[60,:128]-A1[60,:128].mean())-(A1[100,:128]-A1[100,:128].mean())))
b=A1[60,:128]+D1[4,60,:128]; b=b-b.mean()
for k in [60,100]:
    r=A1[k,:128]-A1[k,:128].mean()
    print("candidate4 row60 vs source row",k,"distance",np.linalg.norm(b-r),"cosine",np.dot(b,r)/np.linalg.norm(b)/np.linalg.norm(r))
