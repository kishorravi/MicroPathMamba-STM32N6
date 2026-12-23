# selection: best validation accuracy; ties broken by validation top-1 agreement with FP32, then by order minmax, pct9999, pct999, entropy
import json,sys,numpy as np,onnxruntime as ort
V=np.load('/tmp/q/val_sub.npz')
def logits(p):
    s=ort.InferenceSession(p,providers=['CPUExecutionProvider']); return np.concatenate([s.run(None,{'input':x[None]})[0] for x in V['X']])
order=['minmax','pct9999','pct999','entropy']
out={}
for m in sys.argv[1:]:
    r=json.load(open(f'/tmp/q/sel_{m}.json')); best=max(r[t][0] for t in order if isinstance(r.get(t),list))
    tied=[t for t in order if isinstance(r.get(t),list) and r[t][0]==best]
    if len(tied)>1:
        f=logits(f'/home/user/MicroPathMamba-STM32N6/deploy/{m}_fp32.onnx').argmax(1)
        ag={t:(logits(f'/tmp/q/{m}_sel_{t}.onnx').argmax(1)==f).mean() for t in tied}
        pick=max(tied,key=lambda t:(ag[t],-order.index(t)))
    else: pick=tied[0]; ag={}
    out[m]=dict(pick=pick,val=r[pick][0],tied=tied,agree=ag); print(m,out[m],flush=True)
json.dump(out,open('/tmp/q/picks.json','w'),indent=1,default=float)
