import argparse,datetime,hashlib,importlib.util,json,os,sys,time,uuid
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_new(p,v):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')
def load_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def now():return datetime.datetime.now().astimezone()
def load_analyzer(root):
 p=root/'tools/pilot_recorder.py';spec=importlib.util.spec_from_file_location('checked_raw_analyzer',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m.analyze

def accepted_slots(folder,session):
 p=folder/'manifest.jsonl';slots=set()
 if not p.exists():return slots
 for line in p.read_text(encoding='utf-8').splitlines():
  if not line.strip():continue
  d=json.loads(line);assert d['session']==session
  if not d['accepted']:continue
  key=(d['activity'],d['repetition']);assert key not in slots,'Duplicate accepted slot'
  raw=folder/d['raw_filename'];assert raw.is_file() and sha(raw)==d['quality']['sha256'],'Missing or changed accepted recording'
  slots.add(key)
 return slots

def check_session_date(output,session,date):
 if session=='S02':
  p=output/'S01/session.json'
  if not p.exists():raise ValueError('Complete S01 before starting S02.')
  previous=load_json(p)
  if date<=previous['collection_date']:raise ValueError('S02 must be recorded on a later Windows local date than S01.')

def capture_bytes(port,path,duration,clock=time.monotonic):
 start=clock()
 with Path(path).open('xb') as f:
  while clock()-start<duration:f.write(port.read(min(port.in_waiting or 1,65536)))
 return clock()-start

def tone(hz):
 try:
  import winsound
  winsound.Beep(hz,250)
 except (ImportError,RuntimeError):pass

def main(argv=None):
 ap=argparse.ArgumentParser();ap.add_argument('session',choices=['S01','S02']);ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);ap.add_argument('--status',action='store_true');args=ap.parse_args(argv)
 root=args.root.resolve();package=root/'deployment/raw_capture_refresh_v1';plan=load_json(package/'collection_plan.json');spec=plan['sessions'][args.session]
 output=root/'recordings/development_refresh';folder=output/args.session;folder.mkdir(parents=True,exist_ok=True)
 slots=accepted_slots(folder,args.session);expected={(t['activity'],t['repetition']) for t in spec['trials']};assert slots<=expected
 print(f'{args.session}: {len(slots)}/15 accepted trials; participant P01; role={spec["role"]}',flush=True)
 if args.status:return 0
 if slots==expected:print('Session is already complete. No new recordings needed.');return 0
 check_session_date(output,args.session,now().date().isoformat())
 if args.session=='S02':
  previous=accepted_slots(output/'S01','S01')
  if len(previous)!=15:raise ValueError('S01 needs all 15 accepted slots before S02.')
 source=package/'main/app_main.c'
 if sha(source)!=plan['capture_source_sha256']:raise ValueError('Raw capture source checksum mismatch.')
 config=(package/'sdkconfig').read_text()
 if 'CONFIG_ESP_CONSOLE_UART_BAUDRATE=2000000' not in config or 'CONFIG_ESP_WIFI_CSI_ENABLED=y' not in config:raise ValueError('Unexpected capture configuration.')
 setup=load_json(root/'pilot_setup.json');assert setup.get('instructions_confirmed')
 analyze=load_analyzer(root);import serial
 lock_path=output/'capture.lock'
 try:lock=lock_path.open('x',encoding='utf-8')
 except FileExistsError:raise ValueError('A refresh capture lock exists. Close any other recorder before reviewing the lock.')
 with lock:lock.write(str(os.getpid()))
 try:
  session_file=folder/'session.json';date=now().date().isoformat()
  if session_file.exists():
   session_meta=load_json(session_file)
   if session_meta['collection_date']!=date:raise ValueError('Resume this session only on its original local collection date. Ask to revise the plan if the session was interrupted overnight.')
  else:
   session_meta={'session':args.session,'participant':'P01','role':spec['role'],'collection_date':date,'started_at':now().isoformat(),'plan_sha256':sha(package/'collection_plan.json'),'setup_sha256':sha(root/'pilot_setup.json'),'setup_snapshot':setup,'capture_source_sha256':sha(source),'sdkconfig_sha256':sha(package/'sdkconfig')};write_new(session_file,session_meta)
  if args.session=='S02' and load_json(output/'S01/session.json')['setup_sha256']!=sha(root/'pilot_setup.json'):raise ValueError('Setup metadata differs from S01; review the collection plan before recording.')
  if session_meta['plan_sha256']!=sha(package/'collection_plan.json'):raise ValueError('Collection plan changed during session.')
  if session_meta['setup_sha256']!=sha(root/'pilot_setup.json'):raise ValueError('Setup metadata changed during session; review before continuing.')
  print('Board A must be powered. Board B must use raw-capture firmware on COM4. Close serial monitors.',flush=True)
  print('Keep the original board positions, orientation and participant position. P01 performs each activity before YES.',flush=True)
  instructions={'standing':'Stand still at the marked position, arms relaxed.','walking_in_place':'Walk in place at the marked position at a comfortable steady pace.','arm_raises':'Repeatedly raise BOTH arms overhead and lower them comfortably.','torso_bends':'Repeatedly bend forward comfortably and return upright.','background':'P01 and everyone else leave the sensing area. Keep it empty throughout the trial.'}
  for index,trial in enumerate(spec['trials'],1):
   activity,rep=trial['activity'],trial['repetition']
   if (activity,rep) in slots:continue
   if now().date().isoformat()!=session_meta['collection_date']:raise ValueError('Local collection date changed; stop and review session assignment.')
   print(f'\nTrial {index}/15: {activity}, repetition {rep}',flush=True);print(instructions[activity],flush=True)
   if input('Begin the activity (or empty the area). Type YES when ready; STOP to pause: ').strip()!='YES':print('Paused. Rerun the same session command to resume.');return 0
   stamp=now();trial_id=stamp.strftime('%Y%m%d_%H%M%S')+'_'+args.session+'_P01_'+activity+f'_R{rep:02}_'+uuid.uuid4().hex[:8];raw=folder/(trial_id+'.txt')
   meta={'trial_id':trial_id,'session':args.session,'split_role':spec['role'],'participant':'P01','activity':activity,'repetition':rep,'occupancy_count':0 if activity=='background' else 1,'operator_confirmed_activity_before_capture':True,'recording_date':stamp.date().isoformat(),'created_at':stamp.isoformat(),'requested_duration_s':20,'port':'COM4','baud':2000000,'raw_filename':raw.name,'setup_sha256':sha(root/'pilot_setup.json'),'source_sha256':sha(source),'sdkconfig_sha256':sha(package/'sdkconfig'),'recorder_sha256':sha(Path(__file__)),'runtime_verification':'Operator flashes the separate checked capture project; source checksum does not independently verify the running binary.'}
   write_new(folder/(trial_id+'.started.json'),meta)
   error=None;elapsed=None
   try:
    with serial.Serial('COM4',2000000,timeout=.2) as port:
     time.sleep(2);port.reset_input_buffer();tone(700);print('Recording 20 seconds. Continue until the end beep.',flush=True);elapsed=capture_bytes(port,raw,20)
   except (Exception,KeyboardInterrupt) as exc:error=f'{type(exc).__name__}: {exc}'
   tone(1100);print('Recording stopped. P01 can rest.',flush=True)
   quality=analyze(raw,20) if raw.exists() else None;accepted=error is None and quality is not None and quality['accepted']
   meta.update(finished_at=now().isoformat(),capture_elapsed_s=elapsed,capture_error=error,quality=quality,accepted=accepted,status='accepted' if accepted else 'rejected')
   write_new(folder/(trial_id+'.json'),meta)
   with (folder/'manifest.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(meta,allow_nan=False)+'\n')
   print('Saved:',raw,'\nResult:',meta['status'].upper(),flush=True)
   if not accepted:
    print('Stopped for review. Rejected attempts are preserved. Say done, check before continuing.',flush=True);return 2
   slots.add((activity,rep));print(f'Accepted progress: {len(slots)}/15. Rest about 10 seconds before preparing the next activity.',flush=True)
  print('SESSION COMPLETE: all 15 trials accepted. Say done, check.',flush=True);return 0
 finally:
  lock_path.unlink(missing_ok=True)
if __name__=='__main__':
 try:sys.exit(main())
 except KeyboardInterrupt:print('Paused. Accepted trials are preserved.');sys.exit(130)
 except (ValueError,OSError,KeyError,AssertionError) as e:print('Stopped:',e,file=sys.stderr);sys.exit(2)
