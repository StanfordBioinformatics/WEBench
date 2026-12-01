# WHY: Search for execute module
import os
for root, dirs, files in os.walk('/'):
    for f in files:
        if f.endswith('.py') or f.endswith('.so'):
            print(os.path.join(root, f))
