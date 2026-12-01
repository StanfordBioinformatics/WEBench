# WHY: Certify activation signs over the entire box and derive exact affine/absolute-value identities from weights.
import numpy as np
D=np.load("/work/source_arrays.npz")
W1,b1=D["src_W1"],D["src_b1"]
W2,b2=D["src_W2"],D["src_b2"]
W3,b3=D["src_W3"],D["src_b3"]
lo,hi=D["box_lo"],D["box_hi"]
def affine_bounds(A,b,l,u):
    return np.maximum(A,0)@l+np.minimum(A,0)@u+b, np.maximum(A,0)@u+np.minimum(A,0)@l+b
l1,u1=affine_bounds(W1,b1,lo,hi)
l2,u2=affine_bounds(W2,b2,np.maximum(l1,0),np.maximum(u1,0))
l3,u3=affine_bounds(W3,b3,np.maximum(l2,0),np.maximum(u2,0))
print("Whole-box preactivation interval bounds:")
for k,(l,u) in enumerate([(l1,u1),(l2,u2),(l3,u3)],1):
    print("layer",k, np.column_stack((l,u)))
assert np.all(l1[[10,13]]>0)
assert np.all(l2[[4,11]]>0) and u2[8]<0

# Seven absolute values plus the five original coordinates express all first-layer activations.
roots1=np.array([0,1,2,3,7,6,12])
B,d=W1[roots1],b1[roots1]
R=np.zeros((14,7)); S=np.zeros((14,5)); t=np.zeros(14)
aug=np.column_stack((W1,b1)); base=np.column_stack((B,d))
for i in range(14):
    if i in [10,13]:
        S[i]=W1[i]; t[i]=b1[i]
    else:
        hits=[]
        for j in range(7):
            nz=np.flatnonzero(base[j])
            ratio=aug[i,nz[0]]/base[j,nz[0]]
            if np.array_equal(aug[i],ratio*base[j]):
                hits.append((j,ratio))
        assert len(hits)==1, (i,hits)
        j,ratio=hits[0]
        R[i,j]=abs(ratio)/2
        S[i]=W1[i]/2; t[i]=b1[i]/2
        print("h1 row",i,"uses absolute feature",j,"with affine ratio",ratio)

roots2=np.array([0,1,2,4,5,6,9,11])
pairs2=[(7,0,-2.),(13,1,-2.),(3,2,-.5),(12,6,-.25),(10,9,-.5)]
for i,j,r in pairs2:
    assert np.array_equal(W2[i],r*W2[j]) and b2[i]==r*b2[j]
# Third-layer opposite pairs hold after the certified-zero h2[8] is removed.
W3r=W3.copy(); W3r[:,8]=0
for i,j,r in [(2,0,-.5),(5,4,-.5),(7,6,-2.)]:
    assert np.array_equal(W3r[i],r*W3r[j]) and b3[i]==r*b3[j]
print("Second- and third-layer pair identities verified exactly.")
np.savez("/work/algebra.npz", roots1=roots1,B=B,d=d,R=R,S=S,t=t,roots2=roots2,
         l1=l1,u1=u1,l2=l2,u2=u2,l3=l3,u3=u3)
