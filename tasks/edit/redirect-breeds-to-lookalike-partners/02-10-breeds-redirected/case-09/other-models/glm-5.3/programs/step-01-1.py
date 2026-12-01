# WHY: (1) Inspect the provided weight arrays. (2) Analyse the fc2 row
# geometry for each redirected->target pair (cosine similarity, norms of the
# merged row w_s+w_t and of the contrast w_s-w_t) to validate the merging
# assumption. (3) Build the new output layer by class merging: for each pair
# (s,t) in redirect, the target row becomes the sum of the two trained rows
# (new row_t = w_s + w_t, bias b_s + b_t; the shared pair direction is kept
# and the s-vs-t contrast cancels), and the redirected breed's own row is
# disabled (zero weights, bias -1e5) so its photographs are won by the
# merged row, i.e. classified as the target breed. A logistic-regression
# layer retrained with s and t merged has rows ~ sigma^-1(mu_k - mu_bar);
# the merged class mean is (mu_s+mu_t)/2, so its row is proportional to
# w_s + w_t: this is the standard weight-only approximation of the
# reference retrained layer. Also create two deterministic random test
# inputs for an EXECUTE consistency check.
import numpy as np, os

def getarr(name):
    for get in (lambda: W[name], lambda: getattr(W, name)):
        try:
            return np.asarray(get())
        except Exception:
            continue
    raise RuntimeError('cannot access array %r' % name)

print('files in /work:', sorted(os.listdir('/work')))
for n in ["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b","conv4_w","conv4_b",
          "conv5_w","conv5_b","conv6_w","conv6_b","attn_q","fc1_w","fc1_b","fc2_w","fc2_b","redirect"]:
    a = getarr(n)
    print('%-9s %-12s absmax %.4g' % (n, a.shape, float(np.abs(a).max())))

fc2_w = getarr('fc2_w').astype(np.float64)
fc2_b = getarr('fc2_b').astype(np.float64)
red = getarr('redirect').astype(int)
expected = np.array([[15,19],[16,17],[18,14],[7,2],[5,6],[10,13],[12,11],[9,0],[8,3],[4,1]])
print('redirect array:'); print(red)
print('matches text list:', bool(np.array_equal(red, expected)))

breed = ["Abyssinian","Bengal","Birman","Bombay","Egypt.Mau","MaineCoon","Persian","Ragdoll",
         "RusBlue","Siamese","Beagle","Cocker","Setter","GSP","Pyrenees","Havanese",
         "MinPin","Pug","Samoyed","Yorkie"]
norms = np.linalg.norm(fc2_w, axis=1)
Wn = fc2_w / norms[:, None]
C = Wn @ Wn.T
print('row norms:', np.round(norms, 2).tolist())
print('biases   :', np.round(fc2_b, 2).tolist())
for s, t in red:
    s, t = int(s), int(t)
    rank = int(np.argsort(-C[s]).tolist().index(t))
    sm = fc2_w[s] + fc2_w[t]; ct = fc2_w[s] - fc2_w[t]
    print('%-10s(|w|%.2f)->%-10s(|w|%.2f) cos=%+.3f rank=%d |sum|=%.2f |contrast|=%.2f b_sum=%+.2f' %
          (breed[s], norms[s], breed[t], norms[t], C[s, t], rank,
           np.linalg.norm(sm), np.linalg.norm(ct), fc2_b[s] + fc2_b[t]))

# ---- build the merged output layer ----
new_w = np.zeros((20, 128)); new_b = np.zeros(20)
for s, t in red:
    s, t = int(s), int(t)
    new_w[t] = fc2_w[s] + fc2_w[t]
    new_b[t] = fc2_b[s] + fc2_b[t]
    new_w[s] = 0.0
    new_b[s] = -1.0e5
src = set(int(v) for v in red[:, 0]); tgt = set(int(v) for v in red[:, 1])
print('sources:', sorted(src)); print('targets:', sorted(tgt))
print('partition ok:', (src | tgt) == set(range(20)) and not (src & tgt))
np.savez('/work/answer.npz', new_fc2_w=new_w, new_fc2_b=new_b)
print('saved /work/answer.npz; |w|max=%.4g |b|max=%.4g' % (np.abs(new_w).max(), np.abs(new_b).max()))

# ---- deterministic random inputs for an EXECUTE consistency check ----
rng = np.random.default_rng(0)
x = rng.uniform(-2, 2, size=(2, 3, 64, 64)).astype(np.float64)
np.save('/work/inputs.npy, '.strip().replace(',', ''), x.reshape(2, -1))
print('saved /work/inputs.npy', x.shape)
