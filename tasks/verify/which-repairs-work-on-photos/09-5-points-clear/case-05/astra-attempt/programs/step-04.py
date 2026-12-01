# WHY: Identify weight-space scaling, truncation, and row modifications among candidates.
import numpy as np
z=np.load('/work/head_analysis.npz')
A1,A2,D1,D2=[z[k] for k in ['A1','A2','D1','D2']]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,A in [('fc1',A1),('fc2',A2)]:
    print(name,"sv",np.linalg.svd(A,compute_uv=False)[:20])
print("\nfc1 alignment with row means and source")
for j in range(10):
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print(j,"D-source cosine",np.vdot(D1[j],A1)/(np.linalg.norm(D1[j])*np.linalg.norm(A1)),
          "col-mean dir cos",v[:2,:-1]@np.ones(128)/np.sqrt(128),
          "left row-mean cos",u[:,:2].T@A1[:,:-1].mean(axis=1)/np.linalg.norm(A1[:,:-1].mean(axis=1)))
print("\nCandidate1 fc1 relation")
r=A1[:,:-1].mean(axis=1); d=D1[1][:,:-1].mean(axis=1)
print("fit slope",r@d/(r@r),"resid",np.linalg.norm(d-r*(r@d/(r@r))))
print("rowmeans source fc1 min/max/mean",r.min(),r.max(),r.mean())
print("candidate1 fc2 weight edit row standard deviations",D2[1][:,:-1].std(axis=1))
print("candidate1 fc2 mean edit",D2[1][:,:-1].mean(axis=1))
print("candidate1 fc2 bias edit",D2[1][:,-1])
print("\nCandidate pairs row-by-row fc2 scale (weights only), residual, bias residual")
for j,k in [(0,4),(0,6),(9,2),(3,5),(3,7),(3,8),(7,8)]:
    print("pair",j,k)
    for c in range(12):
        a,b=D2[j,c,:-1],D2[k,c,:-1]
        sc=a@b/(a@a)
        print(c,round(sc,6),round(np.linalg.norm(b-sc*a),6),round(D2[k,c,-1]-sc*D2[j,c,-1],6))
print("\nfc1 relation to leading singular term")
for j,k in [(0,6),(3,7),(3,8)]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    t=s[0]*np.outer(u[:,0],v[0])
    sc=np.vdot(t,D1[k])/np.vdot(t,t)
    print(j,k,"scale",sc,"resid",np.linalg.norm(D1[k]-sc*t))
print("\nrow matching 3 versus 7 and 8, repaired fc2 weight matrices")
for k in [7,8]:
    B=A2+D2[3]; C=A2+D2[k]
    dist=np.linalg.norm(C[:,None,:-1]-B[None,:,:-1],axis=2)
    print(k,"nearest indices",dist.argmin(axis=1),"distance",dist.min(axis=1))
    print("self distances",np.diag(dist))
