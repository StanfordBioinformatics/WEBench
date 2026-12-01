"""Private sidecar for numeric synthetic observations only."""
from __future__ import annotations
import json
import os
from pathlib import Path
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import numpy as np
from . import core
from .recipe import ForwardBudget, ForwardBudgetError, evaluate_construction

LOCK=threading.Lock()


class Oracle:
    def __init__(self,task_path,state):
        self.task=json.loads(Path(task_path).read_text())
        self.state=Path(state);self.state.mkdir(parents=True,exist_ok=True)
        if (self.state/'budget.json').exists():
            raise RuntimeError('one persistent oracle per trial; refusing budget reset')
        self.budget=ForwardBudget();self.elements=0;self.timesteps=0;self.graph_nodes=0
        self.persist()

    def snapshot(self):
        b=self.budget.snapshot()
        b.update(allowed=self.task['observation_limit'],
                 remaining=self.task['observation_limit']-b['used'],
                 observed_scalar_elements=self.elements,
                 observed_timesteps=self.timesteps,observed_graph_nodes=self.graph_nodes,
                 public_input_shape=self.task['public'].get('input_shape'),
                 real_data_feedback=False)
        return b

    def persist(self):core.write(self.state/'budget.json',self.snapshot())

    def action(self,path,body):
        if path=='/check':
            p=core.construct(self.task,body['recipe'])
            return {'valid':True,'shapes':{k:list(v.shape) for k,v in p.items()}}
        if path!='/forward':raise ValueError('unknown endpoint')
        if self.task['observation_limit']==0:
            raise ValueError('description-only Construct has zero observations')
        models,inputs=body.get('models'),body.get('inputs')
        core.validate_inputs(self.task,inputs)
        if not isinstance(models,list) or not 1<=len(models)<=2 or len(set(models))!=len(models):
            raise ValueError('one or two distinct models required')
        names=set(self.task['public'].get('query_models',['source','candidate']))
        if names&{'candidate','target'}:names.update(('candidate','target'))
        if any(n not in names for n in models):raise ValueError('unknown model')
        if len(set('candidate' if n=='target' else n for n in models))!=len(models):
            raise ValueError('duplicate candidate alias')
        if not isinstance(inputs,list) or not 1<=len(inputs)<=8:
            raise ValueError('one to eight synthetic inputs required')
        def numeric(v):
            if isinstance(v,list):return all(numeric(x) for x in v)
            return type(v) in (int,float) and np.isfinite(v)
        if not all(numeric(x) for x in inputs):raise ValueError('finite synthetic numbers only, no descriptors')
        elements=sum(np.asarray(row).size for row in inputs)
        if elements>262144:raise ValueError('synthetic input scalar limit exceeded')
        if set(models)&{'candidate','target'}:core.construct(self.task,body.get('recipe'))
        with LOCK:
            event=self.budget.charge(len(inputs),len(models))
            extent=core.observation_extent(self.task,inputs,len(models))
            self.elements+=extent['scalar_elements'];self.timesteps+=extent['timesteps'];self.graph_nodes+=extent['graph_nodes']
            event['input_extent']=extent
            self.persist()  # durable admission precedes NN execution
        try:
            outputs=core.query(self.task,models,inputs,body.get('recipe'))
            result={'kind':'forward','outputs':outputs}
        except Exception as e:
            result={'kind':'forward','backend_error':f'{type(e).__name__}: {e}'}
        result.update(charge=event,used=self.budget.used,remaining=self.budget.remaining)
        return result


ORACLE=None


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def send(self,code,data):
        payload=json.dumps(core.plain(data),allow_nan=False).encode()
        self.send_response(code);self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
    def do_GET(self):
        self.send(200,ORACLE.snapshot()) if self.path=='/status' else self.send(404,{'error':'unknown endpoint'})
    def do_POST(self):
        started=time.time();body=None
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=8_000_000:raise ValueError('request size limit')
            body=json.loads(self.rfile.read(size))
            result=ORACLE.action(self.path,body);code=200
        except Exception as e:
            code=429 if isinstance(e,ForwardBudgetError) else 400
            result={'error':f'{type(e).__name__}: {e}','used':ORACLE.budget.used,
                    'remaining':ORACLE.task['observation_limit']-ORACLE.budget.used}
        with (ORACLE.state/'requests.jsonl').open('a') as f:
            f.write(json.dumps({'at':started,'path':self.path,'request':body,'response':result,
                                'http_status':code},allow_nan=False)+'\n')
        self.send(code,result)


def main():
    global ORACLE
    ORACLE=Oracle(os.environ.get('CROSSDOMAIN_TASK','/opt/oracle/private/task.json'),
                  os.environ.get('CROSSDOMAIN_STATE','/opt/oracle/state'))
    ThreadingHTTPServer(('0.0.0.0',8000),Handler).serve_forever()


if __name__=='__main__':main()
