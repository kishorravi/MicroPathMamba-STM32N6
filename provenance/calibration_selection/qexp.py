import sys, numpy as np, onnx, onnxruntime as ort, time
from onnxruntime.quantization import quantize_static, CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType
class Rd(CalibrationDataReader):
    def __init__(s,X): s.it=iter([{"input":x[None]} for x in X])
    def get_next(s): return next(s.it,None)
E=np.load('/tmp/q/ext_sub.npz'); X,y=E['X'],E['y']; C=np.load('/tmp/q/calib512.npy')
def acc(path):
    s=ort.InferenceSession(path,providers=['CPUExecutionProvider'])
    p=np.array([s.run(None,{'input':x[None]})[0].argmax() for x in X]); return (p==y).mean()*100
def q(model,tag,method='minmax',ncal=512,excl_types=(),act_sym=False,extra=None):
    pre=f'deploy/{model}_fp32_pre.onnx'; out=f'/tmp/q/{model}_{tag}.onnx'
    g=onnx.load(pre).graph; excl=[n.name for n in g.node if n.op_type in excl_types]
    ex=dict(extra or {}); 
    if act_sym: ex['ActivationSymmetric']=True
    if method!='minmax': ex.setdefault('CalibMovingAverage',False)
    if method=='percentile': ex['CalibPercentile']=ex.get('CalibPercentile',99.999)
    m={'minmax':CalibrationMethod.MinMax,'percentile':CalibrationMethod.Percentile,'entropy':CalibrationMethod.Entropy}[method]
    quantize_static(pre,out,Rd(C[:ncal]),quant_format=QuantFormat.QDQ,per_channel=True,activation_type=QuantType.QInt8,weight_type=QuantType.QInt8,
                    calibrate_method=m,nodes_to_exclude=excl,extra_options=ex)
    return out
if __name__=='__main__':
    model=sys.argv[1]
    print(model,'fp32',round(acc(f'deploy/{model}_fp32.onnx'),2),flush=True)
    for tag,kw in [('mm',{}),('mm_sym',dict(act_sym=True))]:
        t=time.time(); print(tag, round(acc(q(model,tag,**kw)),2), f'{time.time()-t:.0f}s',flush=True)
