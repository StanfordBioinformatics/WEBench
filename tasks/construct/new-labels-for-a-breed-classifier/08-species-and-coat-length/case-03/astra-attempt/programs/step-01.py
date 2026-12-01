# WHY: Inspect only supplied weight tensors to identify useful group structure.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
names = ['Abyssinian','Birman','Bombay','British Shorthair','Egyptian Mau','Ragdoll',
         'American Bulldog','American Pit Bull Terrier','Beagle','English Cocker Spaniel',
         'English Setter','German Shorthaired Pointer','Havanese','Japanese Chin',
         'Keeshond','Leonberger','Miniature Pinscher','Newfoundland','Pug','Samoyed']
A = np.asarray(W['fc2_w'], dtype=np.float64)
b = np.asarray(W['fc2_b'], dtype=np.float64)
F = np.asarray(W['fc1_w'], dtype=np.float64)
c = np.asarray(W['fc1_b'], dtype=np.float64)
Ac = A-A.mean(axis=0)
C = Ac@Ac.T
cos = C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
groups = [[1,5],[0,2,3,4],[9,10,12,13,14,15,17,19],[6,7,8,11,16,18]]
print("Tensor statistics: shape, min, max, norm")
for key in W:
    v=np.asarray(W[key])
    print(key,v.shape, float(v.min()),float(v.max()),float(np.linalg.norm(v)))
print("\nHead row norms:",np.linalg.norm(A,axis=1))
print("Head biases:",b)
print("Centered head singular values:",np.linalg.svd(Ac,compute_uv=False))
print("Head row cosine matrix:\n",cos)
print("\nGroup mean norms:",[np.linalg.norm(Ac[g].mean(axis=0)) for g in groups])
print("Group mean biases:",[b[g].mean() for g in groups])
print("fc1 bias:",c)
print("fc1 row norms:",np.linalg.norm(F,axis=1))
print("head mean row norm:",np.linalg.norm(A.mean(axis=0)))
