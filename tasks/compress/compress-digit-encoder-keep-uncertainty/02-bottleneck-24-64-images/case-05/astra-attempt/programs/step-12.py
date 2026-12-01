# WHY: Analyze EXECUTE recordings without running a network or changing any candidate.
import numpy as np
from pathlib import Path
script = r'''
import numpy as np
from pathlib import Path

def recordings():
    grouped = {}
    for p in sorted(Path("/work").glob("pass_*.npz"), key=lambda p: int(p.stem.split("_")[1])):
        with np.load(p) as f:
            for key in f.files:
                grouped.setdefault(key, []).append(f[key].copy())
    return {k: np.concatenate(v, axis=0) for k, v in grouped.items()}

def summarize():
    r = recordings()
    X = np.load("/work/cal.npy")
    T = r["source__outputs"]
    TD = r["source__decoded"]
    rt = ((TD-X)**2).sum(axis=1)
    print("source mu std", np.std(T[:,:8], axis=0))
    print("source logvar mean/min/max", T[:,8:].mean(axis=0), T[:,8:].min(), T[:,8:].max())
    print("source deterministic reconstruction MSE-sum", rt.mean())
    for key in sorted(r):
        if not key.endswith("__outputs") or key.startswith("source__"):
            continue
        name = key.split("__")[0]
        S = r[key]
        n = len(S)
        if n > len(T):
            continue
        dm = S[:,:8]-T[:n,:8]
        dl = S[:,8:]-T[:n,8:]
        K = (np.expm1(-dl) + dm**2*np.exp(-S[:,8:]) + dl).sum(axis=1)/16
        SD = r[name+"__decoded"]
        delta = ((SD-X[:n])**2).sum(axis=1)-rt[:n]
        print(name, "n", n,
              "KL mean/p95/max", np.round([K.mean(), np.quantile(K,.95), K.max()], 7),
              "mean+1.96SE", K.mean()+1.96*K.std(ddof=1)/np.sqrt(n),
              "deterministic deterioration", delta.mean()/rt[:n].mean(),
              "deterministic upper CI", (delta.mean()+1.96*delta.std(ddof=1)/np.sqrt(n))/rt[:n].mean(),
              "mean logvar change", dl.mean())
    return r
if __name__ == "__main__":
    summarize()
'''
Path("/work/analyze_recordings.py").write_text(script)
exec(compile(script, "/work/analyze_recordings.py", "exec"))
