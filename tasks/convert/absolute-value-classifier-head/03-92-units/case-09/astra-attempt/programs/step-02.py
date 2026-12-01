# WHY: Characterize weight relationships and affine moments, without evaluating any sample.
import numpy as np
D=np.load("/work/data.npz"); S=np.load("/work/stats.npz")
w,b,a=D["src_W"],D["src_b"],D["src_A"]
mu,cov=S["mean"],S["cov"]
wn=np.linalg.norm(w,axis=1)
r=np.c_[w,b]; rn=np.linalg.norm(r,axis=1)
m=w@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",w,cov,w),0))
au=a*rn
u=r/rn[:,None]; cos=u@u.T
print("id  ||w||     bias   ||A||   ||A||*||r||   affine_mean   affine_sd   mean/sd  nearest id/cos")
for i in range(128):
    cs=cos[i].copy();cs[i]=-2;j=np.argmax(cs)
    print(f"{i:3} {wn[i]:8.4f} {b[i]:9.4f} {np.linalg.norm(a[:,i]):7.4f} "
          f"{np.linalg.norm(au[:,i]):9.4f} {m[i]:11.4f} {sd[i]:9.4f} {m[i]/sd[i]:9.2f} {j:3} {cs[j]:.8f}")
print("Most antiparallel augmented pairs")
pairs=sorted([(cos[i,j],i,j) for i in range(128) for j in range(i)])
for co,i,j in pairs[:25]:
    ac=np.dot(au[:,i],au[:,j])/(np.linalg.norm(au[:,i])*np.linalg.norm(au[:,j]))
    print(i,j,"input cosine",co,"output cosine",ac)
print("Strong same-input pairs and output cosine")
for i in range(128):
    for j in range(i):
        if cos[i,j]>.999:
            ac=np.dot(au[:,i],au[:,j])/(np.linalg.norm(au[:,i])*np.linalg.norm(au[:,j]))
            print(i,j,"input cosine",cos[i,j],"output cosine",ac,"norm ratio",rn[i]/rn[j])
print("Covariance eigenvalues:",np.linalg.eigvalsh(cov)[::-1])
