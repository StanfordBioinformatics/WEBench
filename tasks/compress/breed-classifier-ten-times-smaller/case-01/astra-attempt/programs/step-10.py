# WHY: Inspect parameter-norm preservation and construct a second PSD tensor metric.
from pathlib import Path
import sys, importlib, numpy as np
sys.path.insert(0,"/work")
p=Path("/work/compress.py")
s=p.read_text()
s=s.replace('head="soft", attention_scale=1., verbose=True, fitted_stem=False):',
'''head="soft", attention_scale=1., verbose=True, fitted_stem=False,
          schur_metric=False, gain_cap=1.8):''')
s=s.replace('''        C[k]=mu[k][:,None]*mu[k][None,:]*(
            channel_mix*corr+(1-channel_mix)*np.eye(len(mu[k])))''',
'''        if schur_metric:
            t=.9 if k==4 else .733
            channel_gram=.9*(t*corr+(1-t)*corr*corr)+.1*np.eye(len(mu[k]))
        else:
            channel_gram=channel_mix*corr+(1-channel_mix)*np.eye(len(mu[k]))
        C[k]=mu[k][:,None]*mu[k][None,:]*channel_gram''')
s=s.replace('gain=np.clip(norms[k][sel]/np.maximum(an,1e-10),.65,1.8)**restore_power',
'''ratio=norms[k][sel]/np.maximum(an,1e-10)
        gain=np.clip(ratio,.65,gain_cap)**restore_power''')
s=s.replace('        report[f"gain{k}"]=gain',
'''        report[f"gain{k}"]=gain
        report[f"ratio{k}"]=ratio
        report[f"source_norm{k}"]=norms[k]''')
s=s.replace('**report,mu0=mu[0],C6=C[6],','**report,mu0=mu[0],')
p.write_text(s)
import compress
importlib.reload(compress)
compress.build("/work/metric_candidate.npz",fitted_stem=True,verbose=False)
compress.build("/work/schur_candidate.npz",fitted_stem=True,schur_metric=True,verbose=False)
for name in ["metric_candidate","schur_candidate"]:
    d=np.load(f"/work/{name}_design.npz")
    m=np.load("/work/channel_directions.npz")
    print(name)
    for k in range(1,7):
        print(k,"required norm-gain quantiles",
              np.round(np.quantile(d[f"ratio{k}"],[0,.25,.5,.75,1]),3),
              "relative norm-shape dispersion",
              round(float(np.std(d[f"source_norm{k}"]/m[f"m{k}"])/
                          np.mean(d[f"source_norm{k}"]/m[f"m{k}"])),3))
