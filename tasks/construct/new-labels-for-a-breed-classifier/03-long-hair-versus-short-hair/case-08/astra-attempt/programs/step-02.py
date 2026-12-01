# WHY: Analyze correlations and spectral components of the supplied classifier weights, not activations.
import numpy as np
D=np.load("/work/supplied_weights.npz")
F=D["fc2_w"]; b=D["fc2_b"]; A=D["fc1_w"]
names=["Abyssinian","Bombay","British Shorthair","Egyptian Mau","Maine Coon","Persian",
       "American Bulldog","Pit Bull","Basset Hound","Beagle","Cocker Spaniel",
       "English Setter","Havanese","Keeshond","Leonberger","Min Pinscher",
       "Newfoundland","Pomeranian","Pug","Yorkshire"]
y=-np.ones(20); y[[4,5,10,11,12,13,14,16,17,19]]=1
C=F-F.mean(0); K=C@C.T
U,s,V=np.linalg.svd(C,full_matrices=False)
d=y@F/10
print("Mean-contrast bias:",y@b/10)
print("Spectrum: singular value, coat-label component, species-label component")
species=np.r_[-np.ones(6),np.full(14,6/14)]
for k in range(19):
    print(k, round(s[k],4),round(U[:,k]@y,4),round(U[:,k]@species,4))
print("\nPer-breed weight-space alignment with mean coat contrast:")
for k,n in enumerate(names):
    print(k,n,"label",int(y[k]),"dot",round(C[k]@d,4),"norm",round(np.linalg.norm(C[k]),4))
print("\nCentered Gram matrix:")
print(np.round(K,2))
print("\nfc1 row means/norms, fc2 column means/ranges (summary percentiles)")
for name,a in [("fc1 row means",A.mean(1)),("fc1 row norms",np.linalg.norm(A,axis=1)),
               ("fc1 biases",D["fc1_b"]),("fc2 col means",F.mean(0)),
               ("fc2 centered col norms",np.linalg.norm(C,axis=0))]:
    print(name,np.percentile(a,[0,10,25,50,75,90,100]))
print("Coat direction coordinate signs:", np.sum(d>0),np.sum(d<0))
print("Corr fc1 row mean with fc2 column mean:",np.corrcoef(A.mean(1),F.mean(0))[0,1])
