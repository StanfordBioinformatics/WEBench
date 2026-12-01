# WHY: Analyze source weight similarities and target-label alignment; these are weight tensors, not activation examples.
import numpy as np
D = np.load("/work/source_weights.npz")
A, B, b = D["fc2_w"], D["fc1_w"], D["fc2_b"]
names = ["Abyssinian","Birman","Bombay","British Shorthair","Egyptian Mau","Ragdoll",
         "American Bulldog","Pit Bull Terrier","Beagle","Cocker Spaniel","English Setter",
         "Shorthaired Pointer","Havanese","Japanese Chin","Keeshond","Leonberger",
         "Miniature Pinscher","Newfoundland","Pug","Samoyed"]
long = np.array([1,5,9,10,12,13,14,15,17,19])
y = -np.ones(20); y[long] = 1
C = A - A.mean(0)
K = C @ C.T
u,s,v = np.linalg.svd(C, full_matrices=False)
scores = K@y
print("Mean-contrast scores on centered breed weight rows:")
for i in range(20):
    print(i, names[i], "target", int(y[i]), "score", round(scores[i],3),
          "norm", round(np.linalg.norm(C[i]),3))
print("SVD: singular value, target projection, species projection")
species=np.r_[np.ones(6),-np.ones(14)]
for j in range(19):
    print(j, round(s[j],4), round(u[:,j]@y,4), round(u[:,j]@species,4))
print("Nearest breed rows by cosine:")
cos=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
for i in range(20):
    idx=np.argsort(-cos[i])[1:5]
    print(i, [(int(j),round(cos[i,j],3)) for j in idx])
n1=np.linalg.norm(B,axis=1)
n2=np.linalg.norm(C,axis=0)
print("fc1 row norms percentiles",np.quantile(n1,[0,.1,.25,.5,.75,.9,1]))
print("fc2 column norms percentiles",np.quantile(n2,[0,.1,.25,.5,.75,.9,1]))
print("norm correlation",np.corrcoef(n1,n2))
print("fc1 mean row sums percentiles",np.quantile(B.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column means percentiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 singular values:",np.linalg.svd(B,compute_uv=False)[:25])
print("fc2 / fc1 norm-squared ratios:",np.quantile(n2**2/n1**2,[0,.1,.25,.5,.75,.9,1]))
