import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2');os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2');os.environ.setdefault('TF_NUM_INTEROP_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import json,hashlib,time
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from train import evaluate
B=Path(__file__).resolve().parent;OLD=B/'run_v1';OUT=B/'run_v3';OUT.mkdir(exist_ok=True);(OUT/'models').mkdir(exist_ok=True)
LABELS=['standing','walking_in_place','arm_raises','torso_bends','background'];SEEDS=[20261122,20261123,20261124]
SPECS=[{'name':'movement96_small','features':96,'hidden':[16],'mean_augmentation':False},{'name':'movement96_deep','features':96,'hidden':[32,16],'mean_augmentation':False},{'name':'jittered_means128','features':128,'hidden':[32,16],'mean_augmentation':True}]
def dump(name,v):(OUT/name).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(x):return np.concatenate([x.mean(1),x.std(1),np.abs(np.diff(x,axis=1)).mean(1),np.ptp(x,axis=1)],axis=1).astype(np.float32)
def main():
 plan={'purpose':'Bounded follow-up to live-input diagnostics; these diagnostics are development evidence, not final tests.','candidates':SPECS,'seeds':SEEDS,'primary_seed_retained':SEEDS[0],'maximum_epochs':100,'early_stopping':'development loss, patience 12, restore best; LR reduction patience 5','augmentation':'For jittered_means128 only: concatenate original training inputs with one seeded copy with N(0,1) noise in standardized mean features only. Validation and inference inputs are never augmented.','ranking':'Three-seed mean development macro F1, tie-break mean minimum class recall; retain primary-seed model, never select best seed. Report prior statistics model across same three seeds.','normalization':'Original window/channel scaling unchanged. Feature scalers fitted only on original training windows.','files':{n:sha(OLD/n) for n in ['train.npz','development.npz','trial_splits.json','preprocessing_protocol.json','normalization.npz']},'final_test_used':False,'live_diagnostic_use':'Not used for fit, scalers, early stopping or candidate ranking; secondary descriptive replay only after architecture choice.'}
 if (OUT/'experiment_plan.json').exists():assert json.loads((OUT/'experiment_plan.json').read_text())==plan
 else:dump('experiment_plan.json',plan)
 t=np.load(OLD/'train.npz',allow_pickle=False);d=np.load(OLD/'development.npz',allow_pickle=False);splits={r['trial_id']:r['split'] for r in json.loads((OLD/'trial_splits.json').read_text())}
 assert all(splits[str(x)]=='train' for x in t['trial_id']) and all(splits[str(x)]=='development' for x in d['trial_id'])
 assert set(t['trial_id']).isdisjoint(d['trial_id']) and not any('20261116' in str(x) for x in np.concatenate([t['trial_id'],d['trial_id']]))
 ft,fd=stats(t['X']),stats(d['X']);scalers={}
 for width in [96,128]:
  a=ft[:,32:] if width==96 else ft;sc=StandardScaler().fit(a);scalers[width]=(sc.mean_.astype('f4'),sc.scale_.astype('f4'));np.savez(OUT/f'normalization_{width}.npz',mean=scalers[width][0],scale=scalers[width][1])
 results=json.loads((OUT/'development_results.json').read_text()) if (OUT/'development_results.json').exists() else {}
 for spec in SPECS:
  width=spec['features'];m,scale=scalers[width];x=((ft[:,32:] if width==96 else ft)-m)/scale;xd=((fd[:,32:] if width==96 else fd)-m)/scale
  for seed in SEEDS:
   name=spec['name']+'_seed'+str(seed)
   if name in results:continue
   tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(seed);tf.config.experimental.enable_op_determinism()
   xt=x;yt=t['y']
   if spec['mean_augmentation']:
    noisy=x.copy();noisy[:,:32]+=np.random.default_rng(seed).normal(0,1,(len(x),32)).astype('f4');xt=np.concatenate([x,noisy]);yt=np.concatenate([t['y'],t['y']])
   inp=tf.keras.Input((width,),name='features');z=inp
   for units in spec['hidden']:
    z=tf.keras.layers.Dense(units,activation='relu',kernel_regularizer=tf.keras.regularizers.l2(.0001))(z);z=tf.keras.layers.Dropout(.15)(z)
   model=tf.keras.Model(inp,tf.keras.layers.Dense(5,activation='softmax')(z),name=spec['name']);model.compile(optimizer=tf.keras.optimizers.Adam(.0007),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
   opts=tf.data.Options();opts.threading.private_threadpool_size=2
   td=tf.data.Dataset.from_tensor_slices((xt.astype('f4'),yt)).shuffle(len(xt),seed=seed).batch(32).with_options(opts);dd=tf.data.Dataset.from_tensor_slices((xd.astype('f4'),d['y'])).batch(64).with_options(opts)
   class Progress(tf.keras.callbacks.Callback):
    def on_epoch_end(self,epoch,logs=None):
     if epoch==0 or (epoch+1)%20==0:print(name,'epoch',epoch+1,{k:round(float(v),4) for k,v in logs.items()},flush=True)
   begin=time.monotonic();hist=model.fit(td,validation_data=dd,epochs=100,verbose=0,callbacks=[Progress(),tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=12,restore_best_weights=True),tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',patience=5,factor=.5,min_lr=.00005)])
   p=model(xd,training=False).numpy();model.save(OUT/'models'/(name+'.keras'))
   r={'spec':spec,'seed':seed,'parameters':model.count_params(),'epochs_run':len(hist.history['loss']),'best_epoch':int(np.argmin(hist.history['val_loss'])+1),'training_seconds':time.monotonic()-begin,'development':evaluate(d['y'],p.argmax(1),d['trial_id']),'history':{k:[float(v) for v in vals] for k,vals in hist.history.items()},'board_verified':False}
   results[name]=r;np.savez_compressed(OUT/(name+'_development_predictions.npz'),probabilities=p,prediction=p.argmax(1),truth=d['y'],trial_id=d['trial_id'],window_start_s=d['window_start_s']);dump('development_results.json',results)
   print('COMPLETE',name,'acc',r['development']['accuracy'],'f1',r['development']['macro_f1'],'recalls',[round(r['development']['per_class'][l]['recall'],3) for l in LABELS],flush=True)
 assert all(sha(OLD/n)==h for n,h in plan['files'].items())
 ranking=sorted(SPECS,key=lambda spec:(np.mean([results[spec['name']+'_seed'+str(seed)]['development']['macro_f1'] for seed in SEEDS]),np.mean([min(results[spec['name']+'_seed'+str(seed)]['development']['per_class'][l]['recall'] for l in LABELS) for seed in SEEDS])),reverse=True)
 dump('selection.json',{'ranking':[s['name'] for s in ranking],'candidate':ranking[0],'retained_seed':SEEDS[0],'note':'No live diagnostic score used for ranking. Export and descriptive replay still pending.'})
 print('TRAINING_COMPLETE',ranking[0]['name'],flush=True)
if __name__=='__main__':main()
