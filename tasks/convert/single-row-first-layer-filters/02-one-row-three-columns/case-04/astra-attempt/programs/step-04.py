# WHY: Write the final analytic conversion using covariance-weighted
# projection, DC preservation, bounded norm restoration, and a bias
# allowance computed solely from weight/bias tensors.
import numpy as np

z = np.load("/work/source_weights.npz")
m = np.load("/work/conversion_metric.npz")
U, C, K = m["U"], m["C"], m["K"]
anchor, detail = m["anchor"], m["detail"]
es = m["source_energy"]
sel = np.array([6,7,8])
Ktt = K[np.ix_(sel,sel)]

gain_cap = np.sqrt(15.0/3.0)
gain = np.clip(m["detail_gain"], 1.0, gain_cap)
converted = anchor + gain[:,None,None]*detail
enew = np.einsum("oci,cd,ij,odj->o",converted,C,Ktt,converted)

# Estimate the common folded-BN bias offset using only bias and DC weights.
source_color = np.einsum("kc,ocij->okij",U,z["conv1_w"]).reshape(32,3,15)
DC = source_color.sum(axis=-1)
bias = z["conv1_b"].astype(np.float64)
coef = np.linalg.lstsq(np.column_stack([DC,np.ones(32)]),bias,rcond=None)[0]
centered_bias_proxy = bias - DC @ coef[:3]

# Fixed norm-deficit allowance; no activation/output samples or optimization.
sigma = np.sqrt(es)
allowance_coefficient = 1.0/np.sqrt(2.0*np.pi) - centered_bias_proxy/(2.0*sigma)
bias_shift = allowance_coefficient*(es-enew)/sigma
new_bias = bias + bias_shift
new_w = np.einsum("kc,okv->ocv",U,converted)[:,:,None,:]

new_w = np.ascontiguousarray(new_w,dtype=np.float64)
new_bias = np.ascontiguousarray(new_bias,dtype=np.float64)
assert new_w.shape == (32,3,1,3)
assert new_bias.shape == (32,)
assert np.isfinite(new_w).all() and np.isfinite(new_bias).all()
assert max(np.abs(new_w).max(),np.abs(new_bias).max()) <= 1e6
np.savez("/work/answer.npz",conv1_w=new_w,conv1_b=new_bias)

dc_error = np.max(np.abs(new_w.sum(axis=(2,3))-z["conv1_w"].sum(axis=(2,3))))
print("Saved /work/answer.npz")
print("Maximum kernel DC-sum error:",dc_error)
print("Gain cap:",gain_cap)
print("Maximum absolute weight/bias:",np.abs(new_w).max(),np.abs(new_bias).max())
print("Filter: detail gain, source norm, target norm, bias adjustment")
for o in range(32):
    print(o,*np.round([gain[o],sigma[o],np.sqrt(enew[o]),bias_shift[o]],5))
print("Network evaluations performed: none")
