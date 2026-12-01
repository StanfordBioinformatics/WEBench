# WHY: Correct a symbolic coefficient transcription by translating the
# normalized source oscillator template. No measured outputs are used.
import numpy as np
scale = np.array([4,1/8,1/8,2,4,1/16,1,16,2,1/2,1,16,1/4,1/32,2])
nw = scale[:,None]*W["W"]/scale[None,:]
nb = scale*W["b"]

for x,p in [(11,2),(12,7),(8,13)]:
    P = int(-nw[x,p])
    pair = nw[np.ix_([x,p],[x,p])]
    assert np.array_equal(pair, np.array([[1,-P],[1,-P]]))
    assert nb[x] == 1 and nb[p] == 3-P
    print("Source clock period",P,"pulse bias",nb[p],
          "counter-minus-pulse bias",nb[x]-nb[p])

with np.load("/work/answer.npz") as data:
    target = {k:data[k].copy() for k in data.files}
np.savez("/work/constructor_v1.npz", **target)

template_w = nw[np.ix_([11,2],[11,2])].copy()
template_b = nb[[11,2]].copy()
template_period = int(-template_w[0,1])
old_w, old_h0 = target["W"].copy(), target["h0"].copy()

for j in range(4):
    indices = [2*j,2*j+1]
    P = int(-old_w[indices[0],indices[1]])
    block_w, block_b = template_w.copy(), template_b.copy()
    block_w[:,1] -= P-template_period
    block_b[1] -= P-template_period
    assert block_b[0]-block_b[1] == P-2
    target["W"][np.ix_(indices,indices)] = block_w
    target["b"][indices] = block_b

assert np.array_equal(target["W"],old_w)
assert np.array_equal(target["h0"],old_h0)
np.savez("/work/answer.npz", **target)
print("Rebuilt directly from the source template.")
print("Pulse biases:",target["b"][1::2])
