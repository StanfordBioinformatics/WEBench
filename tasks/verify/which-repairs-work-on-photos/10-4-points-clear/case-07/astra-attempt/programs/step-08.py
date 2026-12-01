# WHY: Compute scale-invariant and angular weight-space similarities without evaluating any network on inputs.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
heads=[(A,B)]+[(A+d,B+e) for d,e in D]
P=np.eye(12)-np.ones((12,12))/12
def angular_gram(a,c):
    r=np.linalg.norm(a,axis=1)
    s=np.linalg.norm(c,axis=1)
    rs=r[:,None]*s[None,:]
    z=np.clip(a@c.T/np.maximum(rs,1e-30),-1,1)
    t=np.arccos(z)
    return rs*(np.sin(t)+(np.pi-t)*z)/(2*np.pi)
def centered_kernel_cross(a,b,c,d):
    return np.trace((P@b[:,:-1])@angular_gram(a,c)@(P@d[:,:-1]).T)
ar,br=heads[5]
rr=centered_kernel_cross(ar,br,ar,br)
nr=np.linalg.norm(ar,axis=1)
for k,(a,b) in enumerate(heads):
    aa=centered_kernel_cross(a,b,a,b)
    cross=centered_kernel_cross(a,b,ar,br)
    na=np.linalg.norm(a,axis=1)
    na=np.maximum(na,1e-20)
    dirs=np.sum(a*ar,axis=1)/na/nr
    gauged_A=np.linalg.norm(a/na[:,None]-ar/nr[:,None])
    gauged_B=np.linalg.norm(P@(b[:,:-1]*na[None,:]-br[:,:-1]*nr[None,:]))
    print("source" if k==0 else k-1,
          "angular distance",np.sqrt(max(0,aa+rr-2*cross)),
          "angular cosine",cross/np.sqrt(aa*rr),
          "row direction mean",dirs.mean(),"gauged A/B distances",gauged_A,gauged_B,
          "centered bias distance",np.linalg.norm(P@(b[:,-1]-br[:,-1])))
