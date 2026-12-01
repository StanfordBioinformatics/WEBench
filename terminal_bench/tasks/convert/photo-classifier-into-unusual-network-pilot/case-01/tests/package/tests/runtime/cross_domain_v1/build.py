"""Qualify and freeze the32-case cross-domain Harbor screening campaign."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import secrets
import shutil
import time

from . import core
from .native_worker import prompt

BASE='python@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df'


def text(p,s,mode=None):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s)
    if mode:p.chmod(mode)


def export(task,d):
    if d.exists():raise ValueError('never overwrite an existing task export')
    d.mkdir(parents=True)
    public=core.public_bundle(task)
    core.write(d/'environment/public/task.json',public)
    core.write(d/'environment/private/task.json',task)
    core.write(d/'tests/private/task.json',task)
    for parent in (d/'environment/runtime',d/'tests/runtime'):
        shutil.copytree(Path(__file__).parent,parent/'cross_domain_v1',
                        ignore=shutil.ignore_patterns('__pycache__','*.pyc','review_*.json'))
    for assets in (d/'environment/assets',d/'tests/assets'):
        assets.mkdir(parents=True)
        if task['domain']=='vision':
            for p in (core.ROOT/'campaign_assets').glob('*.npz'):shutil.copyfile(p,assets/p.name)
    # Exact DSL and public arrays are available in the main image. Private task,
    # operator references and real-image assets exist only in sidecar/verifier.
    main=f'''FROM {BASE}
RUN pip install --no-cache-dir numpy==2.5.4
COPY runtime /opt/runtime
COPY public /app/public
ENV PYTHONPATH=/opt/runtime
RUN mkdir -p /app/submission /logs/verifier
WORKDIR /app
'''
    oracle=f'''FROM {BASE}
RUN pip install --no-cache-dir numpy==2.5.4
COPY runtime /opt/runtime
COPY private /opt/oracle/private
COPY assets /opt/oracle/assets
ENV PYTHONPATH=/opt/runtime CROSSDOMAIN_ASSETS=/opt/oracle/assets
RUN mkdir -p /opt/oracle/state
CMD ["python3","-m","cross_domain_v1.oracle"]
'''
    text(d/'environment/Dockerfile',main);text(d/'environment/oracle.Dockerfile',oracle)
    text(d/'environment/.dockerignore','**/__pycache__\n**/*.pyc\n')
    text(d/'environment/docker-compose.yaml','''services:
  main:
    depends_on:
      oracle:
        condition: service_healthy
  oracle:
    build:
      context: ${CONTEXT_DIR}
      dockerfile: oracle.Dockerfile
    expose: ["8000"]
    healthcheck:
      test: ["CMD", "python3", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/status',timeout=2)"]
      interval: 2s
      timeout: 5s
      retries: 30
''')
    counts=json.dumps(task['counts'],separators=(',',':')).replace("'",'')
    text(d/'task.toml',f'''schema_version = "1.4"
artifacts = ["/app/submission/recipe.json", "/app/submission/native_terminal.json", {{source="/opt/oracle/state",service="oracle"}}]
[task]
name = "weightlearn/{task['id']}"
description = "Cross-domain weight programming: {task['operation']} on {task['domain']}, {task['variant']} architecture."
authors = [{{name="WEBench authors"}}]
[metadata]
benchmark = "WEB cross-domain v1"
operation = "{task['operation']}"
domain = "{task['domain']}"
architecture_variant = "{task['variant']}"
level = {task['level']}
parameter_counts = '{counts}'
condition = "restricted native Astra; no real-data feedback"
[verifier]
timeout_sec = 1800.0
environment_mode = "separate"
[agent]
timeout_sec = 1900.0
[environment]
network_mode = "public"
build_timeout_sec = 900.0
cpus = 2
memory_mb = 4096
''')
    text(d/'instruction.md',prompt(public))
    # The solution is operator-only, uploaded only by Harbor's oracle agent.
    text(d/'solution/solve.sh',"#!/bin/sh\nmkdir -p /app/submission\ncat > /app/submission/recipe.json <<'RECIPE'\n"+
         json.dumps(task['reference'],separators=(',',':'))+"\nRECIPE\n",0o755)
    # Separate verifier receives only declared submissions, never unrestricted
    # agent code. Its own runtime is staged in tests, not supplied by the agent.
    text(d/'tests/test.sh','''#!/bin/sh
mkdir -p /logs/verifier
export PYTHONPATH=/tests/runtime
export CROSSDOMAIN_ASSETS=/tests/assets
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m cross_domain_v1.grader --task /tests/private/task.json --out /logs/verifier
status=$?
if [ ! -f /logs/verifier/reward.txt ]; then
  echo "grader_process_failure:$status" > /logs/verifier/grader_error.txt
  echo 0 > /logs/verifier/reward.txt
fi
''',0o755)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True)
    ap.add_argument('--only',nargs='*');ap.add_argument('--fresh-n',type=int,default=10)
    ap.add_argument('--level',type=int,default=0);a=ap.parse_args()
    root=Path(a.root).resolve();root.mkdir(parents=True,exist_ok=True)
    if (root/'plan.json').exists():raise ValueError('frozen campaign already exists')
    hashes={str(p.resolve()):core.file_hash(p) for p in Path(__file__).parent.glob('*.py')}
    frozen=root/'build_code_hashes.json'
    if frozen.exists():
        if json.loads(frozen.read_text())!=hashes:raise ValueError('code changed during interrupted build; use a new root')
    else:core.write(frozen,hashes,once=True)
    seedfile=root/'private/seed_book.json'
    if seedfile.exists():book=json.loads(seedfile.read_text())
    else:
        book={b:{'primary':secrets.randbits(32),'fresh':[secrets.randbits(32) for _ in range(a.fresh_n)],
                 'evaluation':[secrets.randbits(32) for _ in range(a.fresh_n+1)]} for b in core.MODULES}
        core.write(seedfile,book,once=True)
    tasks=[];qualified=[];started=time.time()
    for op,domains in core.MATRIX.items():
        for domain in domains:
            block=op+'__'+domain
            for variant in ('standard','nonstandard'):
                case=f'{block}__{variant}__l{a.level}'
                if a.only and case not in a.only and block not in a.only:continue
                receipt=root/'qualification'/f'{case}.json'
                private=root/'private/tasks'/f'{case}.json'
                if receipt.exists():
                    q=json.loads(receipt.read_text());t=json.loads(private.read_text())
                    if q.get('code_hashes')!=hashes or q.get('primary_task_sha256')!=core.digest(t):
                        raise ValueError('cached qualification binding mismatch')
                else:
                    seeds=book[block]
                    print(json.dumps({'stage':'qualifying','case_id':case}),flush=True)
                    t,q=core.qualify(block,variant,a.level,a.fresh_n,seeds['primary'],seeds['fresh'],seeds['evaluation'])
                    q['code_hashes']=hashes
                    core.write(private,t,once=True);core.write(receipt,q,once=True)
                if {str(p.resolve()):core.file_hash(p) for p in Path(__file__).parent.glob('*.py')}!=hashes:
                    raise ValueError('code changed while qualifying; stop before exporting')
                if q['reference_qualified']:
                    export(t,root/'tasks'/case)
                    qualified.append(case)
                tasks.append({'id':case,'block':block,'domain':domain,'operation':op,'variant':variant,
                              'counts':t['counts'],'reference_qualified':q['reference_qualified'],
                              'qualification_sha256':core.file_hash(receipt),'private_task_sha256':core.file_hash(private)})
                print(json.dumps({'stage':'qualified','case_id':case,'qualified':q['reference_qualified'],
                                  'primary':q['primary'],'fresh_references':q['qualified_reference_n']}),flush=True)
    exported={str(p.relative_to(root)):core.file_hash(p) for p in (root/'tasks').rglob('*') if p.is_file()}
    plan={'format':'web-crossdomain-campaign-v1','created_at':datetime.now(timezone.utc).isoformat(),
          'status':'reference_qualified_pending_independent_admission','tasks':tasks,'qualified_cases':qualified,
          'architecture_variants':['standard','nonstandard'],'information_policy':'description-only Construct; public weights plus <=50 synthetic observations for editing; no real-data feedback',
          'first_final_only':True,'model':'gpt-6-astra','effort':'max','trial_seconds':1800,'max_turns':64,
          'max_algebra_actions':32,'fresh_recipe_replays_nonvision':a.fresh_n,'fresh_recipe_replays_vision':0,'replays_are_independent_Astra_trials':False,
          'hidden_seed_book_sha256':core.file_hash(seedfile),'code_hashes':hashes,'exported_files_sha256':exported,'operator_build_wall_seconds':time.time()-started,
          'GPU_seconds_qualification':0,'historical_vision_anchors':4,'nonvision_screening_cases':28,
          'scope':'Qualified cross-domain structural controls plus four historical visual anchors; not a complete map of all Astra abilities.'}
    core.write(root/'plan.json',plan,once=True)
    core.write(root/'tasks/BUILD_MANIFEST.json',{'format':'web-crossdomain-build-v1','tasks':tasks},once=True)
    print(json.dumps({'stage':'frozen','root':str(root),'qualified':len(qualified),'total':len(tasks)}),flush=True)


if __name__=='__main__':main()
