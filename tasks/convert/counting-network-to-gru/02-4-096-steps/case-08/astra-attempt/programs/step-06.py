# WHY: Analyze EXECUTE results only; no network is evaluated or weights fitted.
import numpy as np, json
r = np.load('/work/pass_1.npz')
print("Saved arrays:", r.files)
src, dst = r['source__outputs'], r['answer__outputs']
e = np.abs(dst-src)
print("Maximum output error:", e.max())
print("Per-output maxima:", e.max(axis=(0,1)))
print("Per-sequence maxima:", e.max(axis=(1,2)))
print("RMS error:", np.sqrt(np.mean((dst-src)**2)))
print("Steps exceeding 1e-4:", np.count_nonzero(np.any(e>1e-4,axis=2)))
m = json.load(open('/work/design.json'))
hs, hg = r['source__state'], r['answer__state']
sc = np.load('/work/canonical.npz')['scales']
for label,bits,col in [('counter24',m['bits24'],6),('counter250',m['bits250'],17)]:
    decoded = hg[:,:,bits] @ (2.0**np.arange(len(bits)))
    print(label, "state mismatch:", np.max(np.abs(decoded-hs[:,:,col]/sc[col])),
          "range:", (decoded.min(),decoded.max()))
for label,col,unit in [('pulse24',28,m['pulse24']),('pulse250',27,m['pulse250'])]:
    print(label, "state mismatch:", np.max(np.abs(hg[:,:,unit]-hs[:,:,col]/sc[col])),
          "event count:", np.sum(hg[:,:,unit]))
digital = hg[:,:,:29]
print("Digital distance from {0,1}:", np.minimum(abs(digital),abs(digital-1)).max())
