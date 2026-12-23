import sys,gc,json,time; sys.path.insert(0,'/tmp/q')
import numpy as np, onnxruntime as ort
import qexp
from qexp import q
V=np.load('/tmp/q/val_sub.npz'); E=np.load('/tmp/q/ext_sub.npz')
def acc(path,D):
    s=ort.InferenceSession(path,providers=['CPUExecutionProvider'])
    p=np.array([s.run(None,{'input':x[None]})[0].argmax() for x in D['X']]); return round((p==D['y']).mean()*100,2)
CF={'minmax':dict(),'pct999':dict(method='percentile',ncal=128,extra={'CalibPercentile':99.9}),
    'pct9999':dict(method='percentile',ncal=128,extra={'CalibPercentile':99.99}),'entropy':dict(method='entropy',ncal=128)}
model=sys.argv[1]; res={}
res['fp32']=(acc(f'deploy/{model}_fp32.onnx',V),acc(f'deploy/{model}_fp32.onnx',E))
for tag,kw in CF.items():
    try:
        pth=q(model,'sel_'+tag,**kw); res[tag]=(acc(pth,V),acc(pth,E))
    except Exception as e: res[tag]=str(e)[:100]
    print(model,tag,res[tag],flush=True); gc.collect()
json.dump(res,open(f'/tmp/q/sel_{model}.json','w'))
