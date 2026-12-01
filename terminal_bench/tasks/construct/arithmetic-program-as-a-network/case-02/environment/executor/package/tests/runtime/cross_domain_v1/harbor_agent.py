"""Host-side Harbor adapter for an isolated, tools-off native Astra session.

Harbor owns environments and verification. The model never receives the shell,
environment object, task files or private sidecar. Only bounded actions cross.
"""
from __future__ import annotations
import asyncio
import json
import os
from pathlib import Path
import shlex

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

ROOT=Path(__file__).resolve().parent.parent
PYTHON=Path('/workspace/WEBench/wsp_bench/.venv/bin/python')


class RestrictedAstra(BaseAgent):
    @staticmethod
    def name():return 'web-restricted-astra'
    def version(self):return 'crossdomain-v1'
    async def setup(self,environment:BaseEnvironment):
        self.logs_dir.mkdir(parents=True,exist_ok=True)

    async def run(self,instruction:str,environment:BaseEnvironment,context:AgentContext):
        public=self.logs_dir/'public.json'
        await environment.download_file('/app/public/task.json',public)
        native=self.logs_dir/'native'
        command=[str(PYTHON),'-m','cross_domain_v1.native_worker','--public',str(public.resolve()),
                 '--out',str(native.resolve())]
        env=os.environ.copy();env['PYTHONPATH']=str(ROOT)
        # Avoid excessive CPU oversubscription among two trials and the verifier.
        env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
        proc=await asyncio.create_subprocess_exec(*command,cwd=ROOT,env=env,
                   limit=8_000_000,
                   stdin=asyncio.subprocess.PIPE,stdout=asyncio.subprocess.PIPE,
                   stderr=asyncio.subprocess.PIPE)
        errors=[]
        async def collect_errors():
            while True:
                line=await proc.stderr.readline()
                if not line:break
                errors.append(line.decode(errors='replace'))
        error_task=asyncio.create_task(collect_errors())
        terminal=None
        try:
            while True:
                line=await proc.stdout.readline()
                if not line:break
                message=json.loads(line)
                if message.get('kind')=='forward':
                    arg=shlex.quote(json.dumps(message['action'],separators=(',',':')))
                    result=await environment.exec('python3 -m cross_domain_v1.oracle_client '+arg,timeout_sec=240)
                    if result.return_code!=0:raise RuntimeError('sidecar controller bridge failed: '+str(result.stderr)[-1000:])
                    feedback=json.loads(result.stdout)
                    proc.stdin.write((json.dumps(feedback)+'\n').encode());await proc.stdin.drain()
                elif message.get('kind')=='finished':
                    terminal=message['terminal']
                    if message.get('recipe_path'):
                        await environment.upload_file(message['recipe_path'],'/app/submission/recipe.json')
                    await environment.upload_file(native/'terminal.json','/app/submission/native_terminal.json')
                    context.metadata={'restricted_native_terminal':terminal,
                                      'information_condition':json.loads(public.read_text())['public']['information_condition']}
                else:raise RuntimeError('unknown native worker bridge message')
            rc=await proc.wait();await error_task
            (self.logs_dir/'worker_stderr.txt').write_text(''.join(errors))
            if rc or terminal is None:
                raise RuntimeError(f'native worker exited {rc}: '+''.join(errors)[-2000:])
        finally:
            if proc.returncode is None:
                proc.terminate()
                try:await asyncio.wait_for(proc.wait(),15)
                except asyncio.TimeoutError:proc.kill();await proc.wait()

