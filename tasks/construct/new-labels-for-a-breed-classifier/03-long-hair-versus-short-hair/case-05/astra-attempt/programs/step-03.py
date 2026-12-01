# WHY: Inspect closed-form, weight-only spectral corrections and their coefficient stability.
import numpy as np
D=np.load("/work/head_analysis.npz")
A,b,F,f,s=[D[k] for k in ["A","b","F","f","s"]]
Ac=A-A.mean(axis=0)
U,t,Vt=np.linalg.svd(Ac,full_matrices=False)
U=U[:,:19]; t=t[:19]; Vt=Vt[:19]
G=Ac@Ac.T
names=["Bengal","Birman","Bombay","British Shorthair","Egyptian Mau","Ragdoll",
       "American Bulldog","American Pit Bull Terrier","Basset Hound","Beagle",
       "English Cocker Spaniel","English Setter","Havanese","Keeshond","Leonberger",
       "Miniature Pinscher","Newfoundland","Pomeranian","Pug","Yorkshire Terrier"]
ridges=[np.median(t*t), np.mean(t*t), 0.25]
print("Median nonzero squared singular value:",np.median(t*t))
print("Mean nonzero squared singular value:",np.mean(t*t))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
raw=s@Ac
for ridge in ridges:
    c=U@((U.T@s)/(t*t+ridge))
    v=c@Ac
    print("\nRidge:",ridge)
    print("cosine to raw:",v@raw/np.linalg.norm(v)/np.linalg.norm(raw))
    print("Source-row coefficients, normalized to mean absolute coefficient 1:")
    cn=c/np.mean(np.abs(c))
    for name,sg,ci in zip(names,s,cn):
        print(f"{name:27} target sign {sg:2.0f}  coefficient {ci: .4f}")
    print("Centered-weight alignments:",np.round(s*(Ac@v),4))
    print("Coefficient sum:",c.sum(),"bias:",float(c@b),"norm:",np.linalg.norm(v))
# Head geometry in the fc1 weight singular basis, not hidden activations.
Q,q,_=np.linalg.svd(F,full_matrices=False)
for ridge in [np.inf,np.median(t*t),np.mean(t*t)]:
    v=raw if np.isinf(ridge) else (U@((U.T@s)/(t*t+ridge)))@Ac
    e=(Q.T@v)**2/np.dot(v,v)
    print("ridge",ridge,"fraction of parameter energy in fc1 top 7 / 16 / 32:",
          e[:7].sum(),e[:16].sum(),e[:32].sum())
