# WHY: Compare only outputs already returned by EXECUTE; do not run or fit any network.
import numpy as np, json
from pathlib import Path
N=2.46139150146327
source=np.concatenate([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in range(1,4)])
report={}
for name in 'ABCD':
    target=np.concatenate([np.load(f'/work/pass_{i}.npz')[f'candidate_{name}__outputs'] for i in range(4,16)])
    err2=np.mean((target-source)**2,axis=1)
    info={
        'n':len(err2),
        'relative_rms':float(np.sqrt(err2.mean())/N),
        'relative_rms_95_upper':float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(len(err2)))/N),
        'max_relative_error':float(np.sqrt(err2.max())/N),
        'class_disagreements':int(np.sum(target.argmax(1)!=source.argmax(1))),
        'tail_count':int(np.sum(np.sqrt(err2)/N>.1)),
    }
    report[name]=info
    print(name,info)
np.savez('/work/comparison_results.npz',source=source,
         **{name:np.concatenate([np.load(f'/work/pass_{i}.npz')[f'candidate_{name}__outputs'] for i in range(4,16)]) for name in 'ABCD'})
Path('/work/comparison_report.json').write_text(json.dumps(report,indent=2))
print("Answer remains the unchanged, previously constructed candidate C:",
      Path('/work/answer.npz').read_bytes()==Path('/work/candidate_C.npz').read_bytes())
