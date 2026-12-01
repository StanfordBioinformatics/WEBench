# WHY: Test weight/bias cancellation at corner coordinates and check available RNG tooling; no network is evaluated.
import numpy as np, importlib.util
a=np.load('/work/source_weights.npz')
A=a['W1']; b=a['b1']
np.set_printoptions(precision=7,suppress=True,linewidth=180)
idx=[0,1,26,27,28,55,728,755,756,757,782,783]
print('corner coordinates',idx)
print('W1 corners + b1\n',A[:,idx]+b[:,None])
print('torch available',importlib.util.find_spec('torch') is not None)
# Infer the scale of feature-dependent structure using first-layer weight tensors only.
print('column mean-square by image row')
print(np.mean(A.reshape(12,28,28)**2,axis=(0,2)))
print('b1 + corner0',b+A[:,0])
print('W2 row norms',np.linalg.norm(a['W2'],axis=1))
