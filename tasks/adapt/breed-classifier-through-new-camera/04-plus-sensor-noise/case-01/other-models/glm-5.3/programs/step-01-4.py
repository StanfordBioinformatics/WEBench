# WHY: Check which result files EXECUTE saved under /work so I can read logits later.
import os
for f in sorted(os.listdir('/work')):
    print(f, os.path.getsize('/work/'+f))
