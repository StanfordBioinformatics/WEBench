# WHY: Examine a revised, explicitly specified semantic weight transformation;
# all calculations concern supplied parameter vectors, not network behavior.
import numpy as np
Z=np.load("/work/supplied_weights.npz")
F=Z["fc2_w"]; b=Z["fc2_b"]
mean=F.mean(axis=0); C=F-mean
names=["Aby","Bengal","Birman","Bombay","Maine","Persian","Ragdoll","RusBlue",
       "Bulldog","PitBull","Beagle","Cocker","Setter","Pointer","Pyrenees",
       "Havanese","Chin","Pinscher","Pug","Samoyed"]
U,s,V=np.linalg.svd(C,full_matrices=False)
a=np.zeros(20)
a[19]=1
for i,j,t in [(15,14,.5),(4,5,.4),(18,8,.5)]:
    a[i]+=t; a[j]-=t
delta=a@C-C[19]
# Fixed ridge spectral filter for transferred contrasts, with its scale
# determined by the median nonzero singular value of the supplied head.
ridge=np.median(s[:-1])**2
shrink=s*s/(s*s+ridge)
P=(V.T*shrink)@V
vectors={
 "direct": a@C,
 "damped_contrasts": C[19]+delta@P,
 "damped_whole_row": (a@C)@P,
}
norms=np.linalg.norm(C,axis=1)
dog=C[8:].mean(0)-C[:8].mean(0); dog/=np.linalg.norm(dog)
print("coefficients",[(names[i],a[i]) for i in np.flatnonzero(a)])
print("bias by same affine combination",float(a@b))
print("median source centered norm",float(np.median(norms)),"ridge",ridge)
for key,q in vectors.items():
    cos=C@q/(norms*np.linalg.norm(q))
    overlap=C@q/norms**2
    print("\n",key,"norm",np.linalg.norm(q),"species component",q@dog,
          "row sum",q.sum())
    print("PC coordinates",np.round(q@V[:10].T,3))
    print("cosines",[(names[i],round(cos[i],3)) for i in np.argsort(-cos)])
    print("relative parameter-row overlaps",
          [(names[i],round(overlap[i],3)) for i in np.argsort(-overlap)[:8]])
print("source row sums",np.round(C.sum(axis=1),3))
print("source species components",np.round(C@dog,3))
np.savez("/work/semantic_geometry.npz", coefficients=a, ridge=np.array(ridge),
         direct=vectors["direct"], damped_contrasts=vectors["damped_contrasts"],
         damped_whole_row=vectors["damped_whole_row"])
