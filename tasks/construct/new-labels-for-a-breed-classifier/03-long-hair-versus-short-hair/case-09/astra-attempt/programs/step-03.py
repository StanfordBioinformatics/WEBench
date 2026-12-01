# WHY: Inspect algebraic coefficient signs and spectral balancing; these use only the supplied head weights and stated grouping.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/weight_geometry.npz")
A,b,F,c,long,short=(z[k] for k in ["A","b","F","c","long","short"])
Ac=A-A.mean(0); bc=b-b.mean()
y=np.full(20,-1.); y[long]=1.
U,S,Vt=np.linalg.svd(Ac,full_matrices=False)
names=["Abyssinian","Bengal","Birman","Bombay","Egyptian Mau","Maine Coon","Persian","Ragdoll","Russian Blue","Siamese",
"Beagle","Cocker Spaniel","English Setter","GSP","Great Pyrenees","Havanese","Mini Pinscher","Pug","Samoyed","Yorkshire"]
cs={}
for lam in [.1,.2,.4,.8,1.6]:
    a=np.linalg.solve(Ac@Ac.T+lam*np.eye(20),y)
    a=a-a.mean()
    a=a/(y@a/20)
    cs["ridge"+str(lam)]=a
for p in [0.,.5]:
    a=U[:,:19]@((S[:19]**(p-1))*(U[:,:19].T@y))
    a=a/(y@a/20)
    cs["power"+str(p)]=a
print("Signed source coefficients (positive retains breed-group sign):")
print("breed                    ", " ".join(f"{k:>10}" for k in cs))
for i,n in enumerate(names):
    print(f"{n:24s}", " ".join(f"{y[i]*a[i]:10.4f}" for a in cs.values()))
print("Projection geometry for mean, ridge .4, ridge .8, power 0:")
vecs={"mean":Ac.T@y, **{k:Ac.T@cs[k] for k in ["ridge0.4","ridge0.8","power0.0"]}}
for k,v in vecs.items():
    v=v/np.linalg.norm(v)
    print(k, "sum",v.sum(), "fc1 bias dot",v@c,"fc1 row sum dot",v@F.sum(1))
    print("signed row projections", y*(Ac@v))
print("Centered row sums:",Ac.sum(1))
print("Centered row squared norms:",np.sum(Ac*Ac,axis=1))
print("Correlation of fc2 bias and row squared norm:",np.corrcoef(b,np.sum(Ac*Ac,axis=1))[0,1])
