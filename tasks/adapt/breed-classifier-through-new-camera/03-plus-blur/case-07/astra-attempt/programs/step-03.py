# WHY: Analyze camera operators and convolution weights only; no image or network evaluation.
import numpy as np
from scipy.special import eval_legendre
D = np.load('/work/source_arrays.npz')
A = D['cam_gain'][0] * D['cam_mix']
k = D['cam_blur']
o = np.arange(-5,6)
print("Camera linear matrix:\n", A)
print("inverse:\n", np.linalg.inv(A))
print("singular values:", np.linalg.svd(A, compute_uv=False))
print("blur variance:", np.sum(k*o**2), "sum:", k.sum())
for key in ['conv1_w', 'conv2_w']:
    w = D[key]
    sh = w.sum((-2,-1))
    dy = np.arange(w.shape[2]) - (w.shape[2]-1)/2
    dx = np.arange(w.shape[3]) - (w.shape[3]-1)/2
    my = np.einsum('oiyx,y->oi',w,dy)
    mx = np.einsum('oiyx,x->oi',w,dx)
    print(key, "spatial DC norm",np.linalg.norm(sh),
          "vertical moment norm",np.linalg.norm(my),
          "horizontal moment norm",np.linalg.norm(mx))
w = D['conv1_w']
print("conv1 per-output: norm; DC RGB; bias")
for j in range(32):
    print(j, np.round(np.linalg.norm(w[j]),4),
          np.round(w[j].sum((1,2)),4), D['conv1_b'][j])
s = A.sum(1)
g = D['cam_gamma']
# Closed-form constant and linear Legendre coefficients of the camera
# response to its full scalar pre-response range z = 2*s*t, t in [-1,1].
P0 = ((1+s)**(g+1) - (1-s)**(g+1))/(2*s*(g+1))
P1 = 3/(2*s**2)*(
    ((1+s)**(g+2)-(1-s)**(g+2))/(g+2)
    - ((1+s)**(g+1)-(1-s)**(g+1))/(g+1))
scale = s/P1
offset = -scale*2*(P0-1)
print("Camera first-degree Legendre inverse: scale",scale,"offset",offset)
print("Resulting photograph-standard-space offset:",np.linalg.solve(A,offset))
print("Midgrey tangent inverse scale:",1/g)
