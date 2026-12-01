# WHY: Bound arithmetic magnitudes over the entire permitted input domain, without evaluating any input.
# Block name: domain_bounds
import numpy as np
z=np.load("/work/answer.npz")
A=np.c_[W["fc1_w"],W["fc1_b"]]+z["U1"]@z["V1"].T
B=np.c_[W["fc2_w"],W["fc2_b"]]+z["U2"]@z["V2"].T

def conv_bound(weight,bias,upper,groups=1):
    # Triangle-inequality upper bound; zero padding and ReLU cannot enlarge it.
    out,cin,kh,kw=weight.shape
    per=out//groups
    bound=np.empty(out)
    kernel_abs=np.abs(weight).sum(axis=(2,3))
    for g in range(groups):
        rows=slice(g*per,(g+1)*per)
        cols=slice(g*cin,(g+1)*cin)
        bound[rows]=kernel_abs[rows]@upper[cols]+np.abs(bias[rows])
    return bound*1.001  # extra numerical slack

upper=np.full(3,100.0)
for n in [1,2,3]:
    upper=conv_bound(W[f"conv{n}_w"],W[f"conv{n}_b"],upper)
    print(f"conv{n} absolute upper bound:",upper.max())
# Max pooling preserves the preceding channelwise upper bounds.
upper=(upper+conv_bound(W["conv4_w"],W["conv4_b"],upper,groups=4))*1.001
print("residual conv4 bound:",upper.max())
for n in [5,6]:
    upper=conv_bound(W[f"conv{n}_w"],W[f"conv{n}_b"],upper)
    print(f"conv{n} absolute upper bound:",upper.max())
print("attention-score absolute bound:",np.abs(W["attn_q"])@upper)
# Attention pooling is a convex combination, so it preserves these bounds.
h_bound=(np.abs(A[:,:128])@upper+np.abs(A[:,-1]))*1.001
logit_bound=(np.abs(B[:,:128])@h_bound+np.abs(B[:,-1]))*1.001
print("fc1 magnitude bound:",h_bound.max())
print("logit magnitude bound:",logit_bound.max())
print("float32 maximum:",np.finfo(np.float32).max)
assert np.isfinite(logit_bound).all()
assert logit_bound.max()<np.finfo(np.float32).max/1e6
print("file keys:",z.files)
print("submitted number count:",sum(z[k].size for k in z.files))
