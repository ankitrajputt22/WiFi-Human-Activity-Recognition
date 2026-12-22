import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','2')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import json,hashlib,time,sys
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from train import evaluate
B=Path(__file__).resolve().parent;OLD=B/'run_v1';OUT=B/'run_v2';OUT.mkdir(exist_ok=True);(OUT/'models').mkdir(exist_ok=True)
LABELS=json.loads((OLD/'preprocessing_protocol.json').read_text())['labels']
SEED=20261122
SPECS=[{'name':'cnn_meanmax','kind':'cnn','transform':'unchanged','filters':[8,16],'head':'meanmax'},
       {'name':'cnn_centered_meanmax','kind':'cnn','transform':'window_center','filters':[8,16],'head':'meanmax'},
       {'name':'cnn_temporal_blocks','kind':'cnn','transform':'unchanged','filters':[4,8],'head':'flatten'},
       {'name':'statistics_mlp','kind':'mlp','transform':'statistics128','hidden':[32,16]}]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def stats(x):
 return np.concatenate([x.mean(axis=1),x.std(axis=1),np.abs(np.diff(x,axis=1)).mean(axis=1),np.ptp(x,axis=1)],axis=1).astype(np.float32)
def transformed(x,kind):
 if kind=='window_center':return (x-x.mean(axis=1,keepdims=True)).astype(np.float32)
 if kind=='statistics128':
  n=np.load(OUT/'statistics_normalization.npz');return ((stats(x)-n['mean'])/n['scale']).astype(np.float32)
 return x

def build(spec):
 reg=tf.keras.regularizers.l2(0.0001)
 inp=tf.keras.Input(shape=(128,) if spec['kind']=='mlp' else (200,32),name='input_features')
 if spec['kind']=='cnn':
  z=tf.keras.layers.Conv1D(spec['filters'][0],5,strides=2,padding='same',activation='relu',kernel_regularizer=reg)(inp)
  z=tf.keras.layers.MaxPooling1D(2)(z)
  z=tf.keras.layers.Conv1D(spec['filters'][1],3,strides=2,padding='same',activation='relu',kernel_regularizer=reg)(z)
  if spec['head']=='meanmax':
   z=tf.keras.layers.Concatenate()([tf.keras.layers.GlobalAveragePooling1D()(z),tf.keras.layers.GlobalMaxPooling1D()(z)])
  else:z=tf.keras.layers.Flatten()(z)
  z=tf.keras.layers.Dense(16,activation='relu',kernel_regularizer=reg)(z)
  z=tf.keras.layers.Dropout(.15)(z)
 else:
  z=inp
  for width in spec['hidden']:
   z=tf.keras.layers.Dense(width,activation='relu',kernel_regularizer=reg)(z)
   z=tf.keras.layers.Dropout(.15)(z)
 return tf.keras.Model(inp,tf.keras.layers.Dense(5,activation='softmax',name='probabilities')(z),name=spec['name'])

def run(spec,seed,train,dev,results):
 name=spec['name']+('' if seed==SEED else '_seed'+str(seed))
 assert name not in results
 tf.keras.backend.clear_session();tf.keras.utils.set_random_seed(seed);tf.config.experimental.enable_op_determinism()
 model=build(spec)
 model.compile(optimizer=tf.keras.optimizers.Adam(.0007),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
 x=transformed(train['X'],spec['transform']);xd=transformed(dev['X'],spec['transform'])
 opts=tf.data.Options();opts.threading.private_threadpool_size=2
 td=tf.data.Dataset.from_tensor_slices((x,train['y'])).shuffle(len(x),seed=seed).batch(32).with_options(opts)
 dd=tf.data.Dataset.from_tensor_slices((xd,dev['y'])).batch(64).with_options(opts)
 class Progress(tf.keras.callbacks.Callback):
  def on_epoch_end(self,epoch,logs=None):
   if epoch==0 or (epoch+1)%20==0:print(name,'epoch',epoch+1,{k:round(float(v),4) for k,v in logs.items()},flush=True)
 start=time.monotonic()
 hist=model.fit(td,validation_data=dd,epochs=100,verbose=0,callbacks=[Progress(),tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=12,restore_best_weights=True),tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',patience=5,factor=.5,min_lr=.00005)])
 probs=model(xd,training=False).numpy();pred=probs.argmax(axis=1)
 train_pred=model(x,training=False).numpy().argmax(axis=1)
 model.save(OUT/'models'/(name+'.keras'))
 r={'spec':spec,'seed':seed,'parameters':model.count_params(),'epochs_run':len(hist.history['loss']),'best_epoch_by_development_loss':int(np.argmin(hist.history['val_loss'])+1),'seconds':time.monotonic()-start,'development':evaluate(dev['y'],pred,dev['trial_id']),'training_accuracy':float(np.mean(train_pred==train['y'])),'history':{k:[float(v) for v in vals] for k,vals in hist.history.items()},'on_board_verified':False}
 np.savez_compressed(OUT/(name+'_development_predictions.npz'),probabilities=probs,prediction=pred,truth=dev['y'],trial_id=dev['trial_id'],window_start_s=dev['window_start_s'])
 results[name]=r;dump(OUT/'development_results.json',results)
 print('CANDIDATE_COMPLETE',name,'accuracy',r['development']['accuracy'],'macro_f1',r['development']['macro_f1'],'recalls',[round(r['development']['per_class'][l]['recall'],3) for l in LABELS],flush=True)
 return r

def main():
 plan={'created_for':'2026-11-27 local model review','candidates':SPECS,'primary_seed':SEED,'additional_seeds_for_selected_cnn':[20261123,20261124],'maximum_epochs':100,'early_stopping':'development loss, patience 12; restores best weights','ranking':'Primary-seed development macro F1, then minimum class recall; report best CNN separately from alternate statistics MLP. Repeat chosen CNN with two fixed additional seeds, do not choose best seed.','training_files':{n:sha(OLD/n) for n in ['train.npz','development.npz','trial_splits.json','preprocessing_protocol.json','normalization.npz']},'limitations':['Development set is reused and contains correlated overlapping windows.','Only 15 development trials, 2 people and one room.','Additional seeds assess training variation, not unseen-date generalization.'],'final_test_evaluated':False}
 if (OUT/'experiment_plan.json').exists():assert json.loads((OUT/'experiment_plan.json').read_text())==plan
 else:dump(OUT/'experiment_plan.json',plan)
 t=np.load(OLD/'train.npz',allow_pickle=False);d=np.load(OLD/'development.npz',allow_pickle=False)
 splits={x['trial_id']:x['split'] for x in json.loads((OLD/'trial_splits.json').read_text())}
 assert all(splits[str(x)]=='train' for x in t['trial_id']) and all(splits[str(x)]=='development' for x in d['trial_id'])
 assert set(t['trial_id']).isdisjoint(d['trial_id'])
 assert all('20261116' not in str(x) for x in np.concatenate([t['trial_id'],d['trial_id']]))
 assert t['X'].shape==(1075,200,32) and d['X'].shape==(540,200,32)
 assert np.isfinite(t['X']).all() and np.isfinite(d['X']).all()
 f=stats(t['X']);scaler=StandardScaler().fit(f)
 np.savez(OUT/'statistics_normalization.npz',mean=scaler.mean_.astype(np.float32),scale=scaler.scale_.astype(np.float32))
 results=json.loads((OUT/'development_results.json').read_text()) if (OUT/'development_results.json').exists() else {}
 for spec in SPECS:
  if spec['name'] not in results:run(spec,SEED,t,d,results)
 cnn=sorted([s for s in SPECS if s['kind']=='cnn'],key=lambda s:(results[s['name']]['development']['macro_f1'],min(results[s['name']]['development']['per_class'][l]['recall'] for l in LABELS)),reverse=True)[0]
 dump(OUT/'primary_selection.json',{'selected_cnn':cnn['name'],'selection':'Only primary-seed scores; seed repeats will not change selected architecture or pick the best seed.','alternate_statistics_model':'statistics_mlp'})
 for seed in plan['additional_seeds_for_selected_cnn']:
  if cnn['name']+'_seed'+str(seed) not in results:run(cnn,seed,t,d,results)
 assert all(sha(OLD/n)==h for n,h in plan['training_files'].items())
 print('IMPROVEMENT_TRAINING_COMPLETE',cnn['name'],flush=True)
if __name__=='__main__':main()
