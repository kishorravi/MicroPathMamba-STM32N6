import sys,time; sys.path.insert(0,'/tmp/q')
from qexp import q, acc
from onnxruntime.quantization import QuantType
model=sys.argv[1]
cfgs=[('pct9999',dict(method='percentile',ncal=256,extra={'CalibPercentile':99.99})),
      ('pct99999',dict(method='percentile',ncal=256,extra={'CalibPercentile':99.999})),
      ('entropy',dict(method='entropy',ncal=128)),
      ('mm_sym',dict(act_sym=True))]
for tag,kw in cfgs:
    t=time.time()
    try: print(model,tag, round(acc(q(model,tag,**kw)),2), f'{time.time()-t:.0f}s',flush=True)
    except Exception as e: print(model,tag,'ERR',str(e)[:200],flush=True)
