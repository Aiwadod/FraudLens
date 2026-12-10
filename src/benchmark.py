"""Fraud Lens: reload saved checkpoints, verify test predictions, benchmark CPU inference.
Run in FULL CODES directory: python benchmark.py
Requires: numpy pandas torch scikit-learn
No retraining; preprocessing is reconstructed from original training dataset.
"""
import os, json, time, importlib.util
import numpy as np
import torch
from sklearn.metrics import average_precision_score

ROOT=os.path.dirname(os.path.abspath(__file__))
DATA=os.path.join(ROOT,'ieee-fraud-detection (1).zip')
EXPERIMENTS=[
 ('Abdullah_ANN.py','Abdullah_Full_Results','ann'),
 ('Fahad_CNN.py','Fahad_Full_Results','cnn'),
 ('Majed_GRU.py','Majed_Full_Results','gru'),
 ('Mohammed_Adversarial_AE.py','Mohammed_Full_Results','ae'),
 ('Abdulwadod_Graph_Proxy.py','Abdulwadod_Full_Results','proxy'),
 ('Abdulwadod_Paper_Based_HGNN.py','Abdulwadod_HGNN_Results','hgnn')]

def import_script(file):
 spec=importlib.util.spec_from_file_location('fraud_'+file.replace('.','_'),os.path.join(ROOT,file))
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def load_weights(model,path):
 try: weights=torch.load(path,map_location='cpu',weights_only=True)
 except TypeError: weights=torch.load(path,map_location='cpu')
 model.load_state_dict(weights,strict=True);model.eval();return model

def timed(fn, count, repeat=5):
 with torch.inference_mode():
  for _ in range(3): fn()
  durations=[]
  for _ in range(repeat):
   t=time.perf_counter();fn();durations.append(time.perf_counter()-t)
 return round(float(np.median(durations))*1000/count,6)

def run():
 torch.set_num_threads(2)
 if not os.path.isfile(DATA): raise FileNotFoundError('Dataset ZIP not found: '+DATA)
 results=[]
 base=import_script('Abdullah_ANN.py')
 print('Loading and preprocessing full dataset; this may take a few minutes...',flush=True)
 df=base.load(DATA,590540)
 X,W,c,y,(a,b)=base.prepare(df)
 for file,folder,kind in EXPERIMENTS:
  print('Checking '+folder+'...',flush=True)
  try:
   module=import_script(file)
   if kind=='hgnn':
    hdf=module.load(DATA,590540)
    hx,hy,ht,hkeys,ha,hb=module.prepare(hdf)
    nbr=module.build_past_neighbors(hkeys,ht,ha,hb,3)
    model=module.HeterogeneousTemporalAttention(hx.shape[1],48,.02)
   elif kind=='ann': model=module.EmbeddingANN(X.shape[1],int(c.max())+1)
   elif kind=='cnn': model=module.DilatedCNN(X.shape[1])
   elif kind=='gru': model=module.AttentionGRU(X.shape[1])
   elif kind=='ae': model=module.AdversarialAE(X.shape[1])
   else: model=module.NeighborAttention(X.shape[1])
   model=load_weights(model,os.path.join(ROOT,folder,'model.pt'))
   with np.load(os.path.join(ROOT,folder,'test_predictions.npz')) as p:
    saved=np.asarray(p['scores']);labels=np.asarray(p['labels'])
   if kind=='hgnn':
    with torch.inference_mode(): reproduced=module.infer(model,np.arange(hb,len(hy)),hx,ht,nbr,256)
    test_count=len(hy)-hb
    # HGNN inference includes feature gathering, but not dataset preprocessing/graph construction.
    ids=np.arange(hb,min(hb+1024,len(hy)))
    def fn(): module.infer(model,ids,hx,ht,nbr,256)
    count=len(ids)
   else:
    feat=W if kind in ('cnn','gru','proxy') else X
    with torch.inference_mode(): reproduced=module.score(model,feat[b:],c[b:] if kind=='ann' else None,kind=='ae')
    test_count=len(y)-b
    xx=torch.from_numpy(feat[b:b+1024]);cc=torch.from_numpy(c[b:b+1024])
    def fn():
     if kind=='ann': return model(xx,cc)
     if kind=='ae': return ((model(xx)-xx)**2).mean(1)
     return model(xx)
    count=len(xx)
   diff=float(np.max(np.abs(reproduced-saved)))
   matches=bool(np.allclose(reproduced,saved,rtol=1e-4,atol=1e-5))
   latency=timed(fn,count)
   row={'experiment':folder,'checkpoint_reload':'PASS','prediction_match':'PASS' if matches else 'FAIL','max_abs_prediction_difference':diff,'auprc_saved':float(average_precision_score(labels,saved)),'cpu_model_inference_ms_per_transaction':latency,'benchmarked_batch_size':count,'test_count':test_count}
  except Exception as exc:
   row={'experiment':folder,'status':'ERROR','error':type(exc).__name__+': '+str(exc)}
  results.append(row);print(json.dumps(row,indent=2),flush=True)
 output=os.path.join(ROOT,'benchmark_results.json')
 with open(output,'w',encoding='utf-8') as f: json.dump({'method':'CPU torch 2 threads, batch 1024 (HGNN internally batches 256), 3 warmups, median of 5 runs; preprocessing excluded; HGNN neighbor gathering included','results':results},f,indent=2)
 print('\nSaved: '+output)

if __name__=='__main__': run()
