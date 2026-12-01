# WHY: Localize the out1/out2/out3 errors from pass_3: find the steps where they occur (pulse steps?) and their pattern.
import numpy as np
d = np.load('/work/pass_3.npz')
ya = d['answer__outputs']; ys = d['source__outputs']
err = np.abs(ya-ys)
for j in [1,2,3]:
    bad = np.argwhere(err[:,:,j] > 1e-4)
    print("out%d: %d bad steps; first 10 (seq,step): %s" % (j, len(bad), [(s,t+1) for s,t in bad[:10]]))
    if len(bad):
        s,t = bad[0]
        print("   first: seq %d step %d: gru=%s src=%s" % (s,t+1,np.array2string(ya[s,t],precision=6),np.array2string(ys[s,t],precision=6)))
        # print the neighborhood
        for tt in range(max(0,t-2), min(512,t+4)):
            print("     step %d: gru %s | src %s | err %s" % (tt+1, np.array2string(ya[s,tt],precision=6), np.array2string(ys[s,tt],precision=6), np.array2string(err[s,tt],precision=6)))
# check whether out0 err is exactly 1 everywhere (bias issue)
print("out0 err unique:", np.unique(np.round(err[:,:,0],9))[:10])
print("out0 err at pulse steps vs not:")
# also check out1's err pattern: is it only at a few steps?
for j in [1,2,3]:
    e = err[:,:,j]
    print("out%d: err histogram: %s" % (j, np.unique(np.round(e[e>1e-4],4))[:15]))
