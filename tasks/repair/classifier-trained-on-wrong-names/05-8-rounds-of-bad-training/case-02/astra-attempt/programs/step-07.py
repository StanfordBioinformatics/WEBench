# WHY: Assess the proposed rank-one fc1 edit using weight products and contrast geometry, not network behavior.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
D=np.load("/work/source_head.npz"); A,a,B,b=[D[k] for k in ("A","a","B","b")]
R=np.load("/work/repair_geometry.npz")
Bn,bn,u,K,P=[R[k] for k in ("Bn","bn","contrast","K","P")]
groups=np.load("/work/geometry.npz")["groups"]
H=np.zeros((3,12))
for i,g in enumerate(groups): H[i,g]=.25
C=np.eye(12)-np.ones((12,12))/12
e=np.ones(128)
z=Bn@A@e
delta=(K@z).mean()
var=sum(np.sum((z[g[:3]]-z[g[:3]].mean())**2) for g in groups)/6
strength=1-(4*var/9)/delta**2
q=(u@A@e)/((u@u)*(e@e))*e
qb=(u@a)/(u@u)
print("Shrinkage strength:",strength)
for name,An,an in [
("source fc1",A,a),
("half fc1 correction",A-.5*np.outer(u,q),a-.5*u*qb),
("noise-shrunk fc1 correction",A-strength*np.outer(u,q),a-strength*u*qb),
("full fc1 correction",A-np.outer(u,q),a-u*qb)]:
    X=C@Bn@An
    cent=H@X; con=K@X
    print("\n",name)
    print("effective centroid Gram:\n",cent@cent.T)
    print("effective contrast/centroid Gram:\n",con@cent.T)
    print("effective contrast Gram:\n",con@con.T)
    print("effective within-group norm:",np.linalg.norm((np.eye(12)-P)@X,axis=1))
    print("within-group contrast singulars:",np.linalg.svd((np.eye(12)-P)@X,compute_uv=False)[:9])
    print("edit norm weights,bias:",np.linalg.norm(An-A),np.linalg.norm(an-a))
    print("fc1 bias extrema:",np.quantile(an,[0,.1,.5,.9,1]))
