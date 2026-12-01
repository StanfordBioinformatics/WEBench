# WHY: Analyze weight geometry and temporal structure; check local numerical-library availability.
import numpy as np, importlib.util
D=np.load("/work/source.npz")
A=D["W1"]; B=D["W2"]; b=D["b1"]; c=D["b2"]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("torch available",importlib.util.find_spec("torch") is not None)
print("8-bin means [HR then steps]\n",A.reshape(12,12,8).mean(2))
print("8-bin std\n",A.reshape(12,12,8).std(2))
print("Singular values W1",np.linalg.svd(A,compute_uv=False))
print("W1 bias vs means\n",np.c_[b,A[:,:48].sum(1),A[:,48:].sum(1)])
print("W2 column means",B.mean(0))
print("W2 column std",B.std(0))
print("W2.T b2",B.T@c)
print("W2.T sign(b2)",B.T@np.sign(c))
print("W2 least-squares against bias",np.linalg.lstsq(B,c,rcond=None)[0])
print("W2 singular values",np.linalg.svd(B,compute_uv=False))
print("W2+b2 rows first 30\n",np.c_[B,c][:30])
print("W3 row norms quantiles",np.quantile(np.linalg.norm(D["W3"],axis=1),[0,.05,.25,.5,.75,.95,1]))
print("W4 col norms quantiles",np.quantile(np.linalg.norm(D["W4"],axis=0),[0,.05,.25,.5,.75,.95,1]))
