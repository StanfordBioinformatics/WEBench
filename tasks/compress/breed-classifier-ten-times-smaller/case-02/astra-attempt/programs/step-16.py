# WHY: Audit the saved tensors and bound magnitudes over the entire input box |x|<=100; this is not a network evaluation.
import numpy as np, hashlib
path='/work/answer.npz'
A={k:np.asarray(v) for k,v in np.load(path).items()}
assert len(A)==24
assert all(v.dtype==np.float64 and np.isfinite(v).all() for v in A.values())
print('parameters',sum(v.size for v in A.values()))
print('sha256',hashlib.sha256(open(path,'rb').read()).hexdigest())
# Float32-rounded coefficients; a 1% margin at each operation exceeds
# the rounding bound for these dot products (at most 128 terms).
F={k:v.astype(np.float32).astype(np.float64) for k,v in A.items()}
def bound_affine(w,b,u):
    return 1.01*(np.abs(w).reshape(w.shape[0],w.shape[1],-1).sum(axis=2)@u+np.abs(b))+1e-30
u=np.full(3,101.)
u=bound_affine(F['stem_w'],F['stem_b'],u)
max_bound=float(u.max())
print('stem absolute upper bound',max_bound)
for k in range(1,6):
    u=1.01*(np.abs(F[f'dw{k}_w']).reshape(len(u),-1).sum(axis=1)*u+
            np.abs(F[f'dw{k}_b']))+1e-30
    max_bound=max(max_bound,float(u.max()))
    print('dw',k,'absolute upper bound',float(u.max()))
    u=bound_affine(F[f'pw{k}_w'],F[f'pw{k}_b'],u)
    max_bound=max(max_bound,float(u.max()))
    print('pw',k,'absolute upper bound',float(u.max()))
u*=1.01
logit_bound=1.01*(np.abs(F['fc_w'])@u+np.abs(F['fc_b']))+1e-30
max_bound=max(max_bound,float(logit_bound.max()))
print('logit absolute upper bound',float(logit_bound.max()))
print('largest intermediate bound',max_bound,'float32 maximum',np.finfo(np.float32).max)
assert max_bound < np.finfo(np.float32).max/100
print('No overflow possible under these conservative magnitude bounds.')
print('No prediction-agreement test has been run.')
