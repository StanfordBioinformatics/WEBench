# WHY: Write /work/answer.npz for verdict 0.0 (case D) using the exact float64 point already tested in pass 2 (row 0 of /work/pass2.npy), with valid placeholder certificate arrays; also save the submitted x (re-loaded from the answer file) as an EXECUTE input for a final confirmation pass, and summarize the EXECUTE differences measured so far.
import numpy as np
p2 = np.load('/work/pass2.npy')
r1 = np.load('/work/pass_1.npz'); r2 = np.load('/work/pass_2.npz')
for name, r in (("pass1", r1), ("pass2", r2)):
    a = r['net_a__outputs'].ravel(); b = r['net_b__outputs'].ravel()
    print(name, "y_A - y_B:", np.round(a - b, 6))
x = p2[0].astype(np.float64).copy()
assert x.shape == (16,) and np.all(np.abs(x) <= 1.0)
ans = dict(
    verdict=np.array([0.0], dtype=np.float64),
    x=x,
    a_kind=np.full((3, 256), 2.0), a_group=np.zeros((3, 256)), a_scale=np.ones((3, 256)),
    b_kind=np.full((3, 256), 2.0), b_group=np.zeros((3, 256)), b_scale=np.ones((3, 256)),
)
np.savez('/work/answer.npz', **ans)
chk = np.load('/work/answer.npz')
print({k: (chk[k].shape, chk[k].dtype) for k in chk.files})
print("x identical bits to tested point:", np.array_equal(chk['x'], p2[0]), " max|x| =", np.abs(chk['x']).max())
print("x =", repr(chk['x']))
np.save('/work/verify_x.npy', chk['x'][None, :])
