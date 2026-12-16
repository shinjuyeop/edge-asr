import {sourceReview, reviewTranscript} from './review.mjs';
import {captionPresentation, captionVtt, continuousCaption, finalRecords, isCaptionEvent} from './captions.mjs';
import {microphoneAvailable, openBrowserMic} from './browser-mic.mjs';
const schedulerNames={
  latest:'최신 입력 우선', paced:'처리량에 따라 간격 조절', headroom:'예상 완료 시간과 남은 여유',
  headroom_followup:'후속 요청의 접두부 시간과 여유', first_text:'첫 유용한 본문까지의 예상 시간',
  first_text_budget:'첫 본문 우선 · 새 음성과 접두부 비용으로 후속 선택',
};
const thermalNames={pace:'열 상태에 따라 간격 조절',pause:'열 상태에 따라 일시 대기'};
const loggedFlag=(value,on,off)=>value===true?on:value===false?off:'기록 없음';
const loggedSeconds=value=>value==null?'기록 없음':`${value}초`;

export function synchronizedAudio(first, second) {
  const identity = run => run.sources.map(s => [s.id, s.audio_sha256, s.start, s.end, s.reference]);
  return first?.terminal && second?.terminal && first.complete_input && second.complete_input &&
    first.input_pacing !== 'unpaced' && second.input_pacing !== 'unpaced' &&
    Boolean(first.audio?.sha256) && first.audio.sha256 === second.audio?.sha256 &&
    first.audio.frames === second.audio.frames &&
    JSON.stringify(identity(first)) === JSON.stringify(identity(second));
}

const phaseTitle = e => e?.display_phase === 'refine' ? 'REFINE 교정' :
  e?.display_phase === 'live' ? 'LIVE' : e?.display_phase === 'terminal' ? '배출 종료' :
  e?.kind === 'final' ? '확정' : e ? '부분 결과' : '대기';

export function runConditions(run){
  const m=run.config?.model||{},s=run.settings||{};
  const extra=[
    ['양자화',run.quantization],['평가 자료',run.experiment?.dataset],['실험 단계',run.experiment?.stage],
    ['실행 날짜',run.started_at?new Date(run.started_at).toLocaleDateString('ko-KR',{timeZone:'Asia/Seoul'}):run.experiment?.date],
    ['CPU 상한',run.experiment?.cpu_max_khz?`${run.experiment.cpu_max_khz/1e6}GHz`:null],
    ['평균 실클럭',Number.isFinite(run.experiment?.clock_mhz)?`${run.experiment.clock_mhz.toFixed(0)}MHz`:null],
    ['Git 커밋',run.source_commit],['실행 ID',run.name?.split('/').at(-1)||run.id],
  ].filter(([,value])=>value!=null);
  if(run.kind==='hybrid_paced_replay')return [
    ['모델',m.family],['LIVE 공급',loggedSeconds(s.frame_s)],['스레드',String(m.num_threads)],
    ...(m.family==='hybrid-full'?[['REFINE',`${s.refine_chunk_s}초 / trim ${s.refine_trim_s}초 · ${s.refine_context}`]]:[]),
    ['원음 간격',loggedSeconds(s.gap_s)],['시점','전체 연속 전사의 발행 시각'],...extra
  ];
  let partial;
  if(s.partial_mode==='continuous'){
    const policy=s.continuous_policy;
    const label=policy==null?'연속 정책 기록 없음':schedulerNames[policy]?`${policy} · ${schedulerNames[policy]}`:policy;
    const thermal=thermalNames[s.partial_thermal_policy]||s.partial_thermal_policy||'열 정책 기록 없음';
    partial=`연속 수정 / ${label} / 첫 ${loggedSeconds(s.partial_after_s)} / 새 음성 ${loggedSeconds(s.partial_min_new_s)} / ${thermal}`;
  }else if(s.partial_mode==='adaptive'){
    const budget=s.adaptive_policy==='budgeted'?`·첫 요청 보호 / ${s.partial_max_calls??'—'}회·${loggedSeconds(s.partial_budget_s)} 예산`:'';
    partial=`가변${budget} / 첫 ${loggedSeconds(s.partial_after_s)} / 새 음성 ${loggedSeconds(s.partial_min_new_s)} / 끝 여유 ${loggedSeconds(s.partial_tail_margin_s)}`;
  }else{
    partial=`첫 ${loggedSeconds(s.partial_after_s)} / 다음 ${loggedSeconds(s.partial_followup_s??s.partial_interval_s)} 뒤 / 이후 ${loggedSeconds(s.partial_interval_s)}`;
  }
  const fields=[['모델',`${m.family||'준비 중'} · ${m.quantization||'—'}`],
    ['스레드',`${m.num_threads??'—'} / ${m.num_threads_batch??'—'}`],
    ['고정 KV',loggedFlag(m.cache_text_prefix,'사용','미사용')],['부분 요청',partial],
    ['짧은 첫 결과 후속',loggedFlag(s.protect_short_followup,'4자 미만·1회 비용 예산 예외','사용 안 함')],
    ['구간',loggedSeconds(s.max_segment_s)],['VAD',`${s.vad_preprocess||'—'} / ${s.vad_threshold??'—'}`],
    ['표시',loggedFlag(s.token_stream,'생성 중 토큰','완성 문자열')]];
  if(s.first_snapshot_cap_s!=null)fields.push(['첫 부분 PCM 상한',loggedSeconds(s.first_snapshot_cap_s)]);
  if(s.partial_after_display_s!=null)fields.push(['부분 결과 뒤 후속 대기',loggedSeconds(s.partial_after_display_s)]);
  if(s.vad_min_silence_s!=null)fields.push(['VAD 최소 무음',loggedSeconds(s.vad_min_silence_s)]);
  if(s.vad_short_span_s!=null)fields.push(['종료를 0.2초 더 기다리는 발화 길이',loggedSeconds(s.vad_short_span_s)]);
  if(s.split_on_pause!=null)fields.push(['쉼 경계 분할',loggedFlag(s.split_on_pause,'사용','사용 안 함')]);
  if(s.boundary_target_s!=null)fields.push(['쉼 경계 탐색 시작',loggedSeconds(s.boundary_target_s)],['저에너지 뒤 재개도 분할',loggedFlag(s.boundary_energy_valley??false,'사용','사용 안 함')]);
  if(s.boundary_lookback_s!=null)fields.push(['강제 확정 전 양측 음향 검토',loggedSeconds(s.boundary_lookback_s)]);
  if(s.boundary_end_grace_s!=null)fields.push(['강제 분할 전 확인할 뒤 음성',loggedSeconds(s.boundary_end_grace_s)]);
  if(s.boundary_pause_center)fields.push(['쉼 내부 경계','VAD 확률 회복과 원음 에너지 중심']);
  if(s.defer_provisional_punctuation)fields.push(['미확정 끝 문장부호','뒤 본문 또는 확정 때 표시']);
  if(run.caption_display){
    const d=run.caption_display,p95=d.raw_to_display_s?.p95;
    fields.push(['확정 후처리',d.unavailable?'원본 표시 · 모델 불러오기 실패':
      run.hasFormattedCaptions===false&&run.terminal?'후처리 이벤트 없음 · 원본 전사':
      d.scope==='offline'?'저장 전사에 사후 적용 · 발행 지연 미측정':
      `Kiwi · 원본 확정→후처리 p95 ${p95==null?'미측정':(p95*1000).toFixed(1)+'ms'}`]);
    if(d.partial_spacing){
      const spacing=d.partial_spacing,delay=spacing.raw_to_display_s?.p95;
      fields.push(['실시간 띄어쓰기',`최근 ${spacing.recent_chars}자 · 추가 표시 p95 ${delay==null?'미측정':(delay*1000).toFixed(1)+'ms'}`]);
    }
  }
  if(s.onset_context_s!=null)fields.push(['발화 재개 앞 문맥',loggedSeconds(s.onset_context_s)]);
  if(s.onset_context_max_gap_s!=null)fields.push(['재개 문맥 적용 최대 공백',loggedSeconds(s.onset_context_max_gap_s)]);
  if(run.audio_accelerator?.boundary==='zipformer_a3n'){
    const warmup=run.audio_accelerator.warmup_calls.reduce((a,b)=>a+b,0);
    const input=run.native_decode_steps==null?'':` · 본 입력 ${run.native_decode_steps}회 완료`;
    fields.push(['오디오 가속',`Hailo-8L · A3n · 워밍업 ${warmup}회 확인${input}`]);
  }else if(run.audio_accelerator)fields.push(['오디오 가속','Hailo-8L · CNN (워밍업 장치 호출 확인)']);
  if(m.family==='zipformer'){
    const method=m.decoding_method==='modified_beam_search'?`Beam ${m.max_active_paths}`:'Greedy';
    fields.push(['탐색',method],['무음 종료',loggedSeconds(m.endpoint_silence_s)]);
    if(Number.isFinite(run.input_chunk_ms))fields.push(['PCM 공급 간격',`${run.input_chunk_ms}ms`]);
    if(m.blank_penalty!=null)fields.push(['Blank penalty',String(m.blank_penalty)]);
    if(m.encoder)fields.push(['Encoder',m.encoder]);
  }
  if(s.gap_s!=null)fields.push(['원음 간격',loggedSeconds(s.gap_s)]);
  if(m.family==='qwen3_gguf'){fields[0][0]='텍스트';fields.splice(1,0,['오디오',m.audio_quantization??'—']);}
  const windowSeconds=m.partial_audio_window_ms!=null?m.partial_audio_window_ms/1000:m.partial_audio_window_s;
  if(windowSeconds)fields.splice(3,0,['부분 음성 창',`${windowSeconds}초 / 캐시 ${loggedFlag(m.partial_audio_window_cache,'켬','끔')} / 확정은 전체 구간`]);
  return [...fields,...extra];
}

export function createListener(browser=globalThis) {
  const {document, window, AudioContext, fetch, performance, devicePixelRatio,
    requestAnimationFrame, setTimeout, setInterval, Blob, navigator, URL}=browser;
  const $ = id => document.getElementById(id);
  const sec = value => value == null ? '—' : `${value.toFixed(2)}초`;
  const clock = value => `${Math.floor(Math.max(0,value)/60).toString().padStart(2,'0')}:${Math.floor(Math.max(0,value)%60).toString().padStart(2,'0')}`;
  let catalog, mode='replay', run=null, events=[], cursor=0, epoch=0, loadingAudio=false;
  let pollInFlight=null, nextBackgroundPoll=0;
  let context, gain, buffer, node, playing=false, baseContext=0, baseOffset=0, position=0;
  let calibration=null, clockSamples=[], observations=[], lastEventKey='', tableKey='';
  let lastArrival=null, follow=false, currentSource=-1, busy=false, selectionDirty=false;
  let audioEnded=false, completionNotified=false, resultsShown=false;
  let review=null, reviewDone=false, historyKey=null, lastDomText=null;
  let peer=null, peerReview=null, peerKey='';
  let archiveSelection=null, formattedRun=false, formattedPeer=false;
  let runLiveSpacing=false, peerLiveSpacing=false, captionViewChosen=false;
  let livePresentation;
  let browserTicket=null, browserCapture=null, micClockOrigin=null, micFrames=0;
  let micLatency=null, micUpload=null, micRtt=null, micInFlight=null;
  const browserSelected=()=>$('microphoneSource').value==='browser';
  const remoteRun=()=>run?.input?.source==='browser'||
    Boolean(run&&catalog?.active?.id===run.id&&catalog.active.microphone_source==='browser');
  const ticket=id=>browserTicket?.id===id?{microphone_token:browserTicket.value}:{};
  const reviewing = () => mode==='replay' && !isMic() && $('replayStyle').value==='source';
  const isMic = () => run?.input?.kind==='microphone';
  const isLive = () => mode!=='replay';
  const isHybrid = row => row?.kind === 'hybrid_paced_replay';
  const playbackEnd = () => Math.max(buffer?.duration||0,run?.end_s+1||0,peer?.end_s+1||0);

  async function api(path, body) {
    const response=await fetch(path, body ? {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)} : {cache:'no-store'});
    const value=await response.json();
    if(!response.ok) throw Error(value.error || `HTTP ${response.status}`);
    return value;
  }
  function notice(text,error=false){$('notice').textContent=text;$('notice').classList.toggle('error',error);}
  function setCaption(name,text){
    const node=$(name);
    if(node.textContent===text)return;
    const followTail=node.scrollHeight-node.clientHeight-node.scrollTop<12;
    node.textContent=text;
    if(followTail)node.scrollTop=node.scrollHeight;
  }
  function connection(connected){$('connection').textContent=connected?'연결됨':'연결 확인 필요';$('connection').dataset.state=connected?'connected':'error';}
  function option(value,label){const o=document.createElement('option');o.value=value;o.textContent=label;o.title=label;return o;}
  const curated=()=>Boolean(catalog?.recording_models);
  const listenGroups=()=>catalog?.datasets.find(d=>d.id===$('recordDataset').value)?.recordings||{};
  const modelInfo=key=>catalog?.recording_models?.[key];
  function selectedRecord(group,historySelect){
    return group?.history.find(e=>e.id===$(historySelect).value)||group?.representative;
  }
  function replaySelection(){
    if(archiveSelection)return archiveSelection;
    if(!curated())return {id:$('runSelect').value,other:$('peerSelect').value};
    const groups=listenGroups();
    return {
      id:selectedRecord(groups[$('runSelect').value],'historyRun')?.id,
      other:selectedRecord(groups[$('peerSelect').value],'historyPeer')?.id,
    };
  }
  const profileModel=id=>Object.values(catalog?.recording_models||{}).find(model=>model.profile===id);
  const profileBlocked=profile=>profile?.requires_hailo&&catalog?.hailo?.status==='unavailable';
  function audioContext(){if(!context){context=new AudioContext();gain=context.createGain();gain.gain.value=Number($('volume').value);gain.connect(context.destination);}return context;}
  function outputTime(){const stamp=context?.getOutputTimestamp?.();return stamp?.contextTime>0 ? stamp.contextTime : context?.currentTime || 0;}
  function nowPosition(){if(mode==='mic'&&run?.terminal)return Math.max(run.audio?.duration_s||0,run.end_s||0);if(mode==='mic'&&follow&&calibration){const t0=run?.clock?.t0_monotonic_s||run?.scheduled?.start_monotonic_s;return t0?Math.max(0,performance.now()/1000+calibration.offset-t0):0;}return playing ? Math.max(0,baseOffset+outputTime()-baseContext) : position;}
  function stopAudio(){position=nowPosition();if(node){try{node.stop();}catch{}node.disconnect();node=null;}playing=false;}
  function playAudio(offset=0,delay=0){
    stopAudio();const ctx=audioContext();baseContext=ctx.currentTime+Math.max(0,delay);baseOffset=offset;position=offset;
    const audioEnd=reviewing()&&review?review.audioEnd:buffer.duration;
    if(offset<audioEnd){node=ctx.createBufferSource();node.buffer=buffer;node.connect(gain);node.start(baseContext,offset,audioEnd-offset);}
    playing=true;$('play').textContent=mode==='live'?'라이브 청취 중':'일시정지';
  }
  function selectReview(index){
    stopAudio();review=sourceReview(run?.sources||[],events,index);reviewDone=false;
    peerReview=review&&peer?sourceReview(peer.sources,peer.events,index):null;
    if(peerReview)review.end=Math.max(review.end,peerReview.end);
    position=review?.start||0;lastEventKey='';resultsShown=false;$('finalResult').open=false;
    $('play').textContent='재생';
    if(review){$('seek').min=review.start;$('seek').max=review.end;notice(`원음 ${index+1}을 듣고 확정 결과에서 멈춥니다.`);}
    updateControls();renderCaption(position);drawWave();
  }
  function finishReview(){
    stopAudio();position=review.end;reviewDone=true;lastEventKey='';
    $('play').textContent='이 음원 다시 듣기';$('finalResult').open=true;
    notice(review.index+1<run.sources.length?'확정 결과를 확인한 뒤 다음 음원을 누르세요.':'마지막 원음입니다. 확정 결과를 확인하세요.');
    updateControls();
  }
  async function synchronize(){
    const before=performance.now()/1000;const r=await api('/api/clock');const after=performance.now()/1000;
    const rtt=Math.max(0,after-before-(r.sent_s-r.received_s));
    const sample={offset:((r.received_s-before)+(r.sent_s-after))/2,rtt,at:after};
    clockSamples.push(sample);clockSamples=clockSamples.filter(s=>after-s.at<30).slice(-20);
    calibration=clockSamples.reduce((a,b)=>a.rtt<b.rtt?a:b);
    observations.push({type:'clock',...sample});
  }
  async function calibrate(){for(let i=0;i<4;i++)await synchronize();}
  function updateControls(){
    for(const id of ['replayTab','liveTab','micTab','runSelect','profileSelect','recordDataset','recordResearch','liveResearch','historyRun','historyPeer','backToModels','savedMic','liveDataset','sourceSelect','joinSelect','joinRun','deviceSelect','microphoneSource','micDuration','micReference','refreshDevices'])$(id).disabled=busy;
    const micMode=mode==='mic';
    const micActive=micMode&&Boolean(run&&!run.terminal);
    const micStarted=micActive&&Boolean(follow||run.scheduled||['replaying','draining'].includes(run.status));
    $('browserMicOption').hidden=!catalog?.allow_browser_microphone;
    const owner=Boolean(run&&browserTicket?.id===run.id);
    const recording=Boolean((remoteRun()&&run&&!run.terminal)||browserCapture);
    for(const id of ['microphoneSource','deviceSelect','micDuration','refreshDevices'])$(id).disabled||=mode==='mic'&&recording;
    $('loadRun').disabled=busy||!replaySelection().id;
    $('loadRun').hidden=mode==='replay'&&isMic();
    $('runSelect').disabled=busy||!$('runSelect').value;
    $('joinSelect').disabled=busy||(curated()?!$('joinSelect').value:!catalog?.runs.length);$('joinRun').disabled=$('joinSelect').disabled;
    $('profileSelect').disabled=busy||!catalog?.profiles.length;
    $('sourceSelect').disabled=busy||!catalog?.profiles.length;
    $('sort').disabled=busy||!run?.sources?.length;
    $('replayStyle').disabled=busy||isMic();
    $('replayOptions').hidden=Boolean(isMic());
    $('nextSource').hidden=!reviewing();
    $('nextSource').disabled=busy||!buffer||!review||review.index+1>=run.sources.length;
    $('rewind').textContent=reviewing()?'이 음원 처음부터':'처음부터';
    $('micReference').disabled=busy||(mode==='mic'&&run&&!run.terminal);
    $('prepare').disabled=busy||!catalog?.profiles.length||Boolean(catalog?.active)||(mode==='mic'&&!$('deviceSelect').value);
    const profile=catalog?.profiles.find(row=>row.id===$('profileSelect').value);
    $('prepare').disabled ||= curated()&&(!profile||Boolean(profileBlocked(profile)));
    $('prepare').disabled ||= Boolean(profile?.requires_hailo && catalog?.hailo?.status==='unavailable');
    $('prepare').hidden=micActive;
    $('peerSelect').disabled=busy||mode!=='replay';
    const canPlay=micMode?(micActive?!micStarted&&run.status==='ready':Boolean(buffer)):
      buffer&&(mode!=='live'||(!run?.terminal&&['ready','replaying'].includes(run?.status)));
    $('play').disabled=busy||selectionDirty||!canPlay;
    $('play').hidden=micMode&&(micActive?(micStarted||run.status!=='ready'):!run?.audio);
    $('stopRun').disabled=busy||!isLive()||!run?.can_stop;
    $('stopRun').hidden=micMode&&!(micActive&&run.can_stop);
    $('stopRun').textContent=micMode?(micStarted?'강제 중단':'준비 취소'):'이 평가 중단';
    $('finishMic').disabled=busy||mode!=='mic'||!run?.can_stop||run?.status!=='replaying';
    $('finishMic').hidden=!micMode||run?.status!=='replaying';
    if(remoteRun()&&!run.terminal){
      $('play').disabled||=!owner||Boolean(browserCapture)||run.status!=='ready';
      $('stopRun').disabled||=!owner;
      $('finishMic').disabled||=!owner||!browserCapture;
    }
    $('micExports').hidden=!(isMic()&&run.terminal&&run.audio);
    for(const id of ['saveMicRaw','saveMicSpaced','saveMicVtt'])$(id).disabled=!events.some(e=>e.type==='result'&&e.kind==='final'&&e.status==='success'&&e.hypothesis);
    $('seek').disabled=busy||isLive()||!buffer;$('rewind').disabled=$('seek').disabled;
    $('seek').hidden=$('rewind').hidden=$('volumeControl').hidden=$('sync').hidden=micMode;
    $('wave').hidden=$('clockText').hidden=micMode&&!micStarted&&!run?.audio;
    $('referenceCaption').hidden=micMode&&!run?.input?.reference;
    $('measurement').hidden=$('sourceReview').hidden=micMode&&!run?.terminal;
    $('finalResult').hidden=$('networkHistory').hidden=micMode&&!micStarted&&!run?.terminal;
    for(const button of $('sourceRows').querySelectorAll('button')){button.disabled=$('seek').disabled;button.closest('tr').classList.toggle('listenable',!button.disabled);}
  }
  function releaseBrowserCapture(){
    const capture=browserCapture;
    browserCapture=null;
    return capture;
  }
  function clearRun(){
    releaseBrowserCapture()?.close();
    micClockOrigin=micLatency=micUpload=micRtt=micInFlight=null;micFrames=0;
    stopAudio();epoch++;run=null;events=[];historyKey=null;lastDomText=null;buffer=null;cursor=0;position=0;lastEventKey='';tableKey='';
    livePresentation=null;
    review=null;reviewDone=false;$('seek').min=0;
    peer=null;peerReview=null;peerKey='';$('peerCaption').hidden=true;
    formattedRun=formattedPeer=runLiveSpacing=peerLiveSpacing=captionViewChosen=false;
    $('captionView').value='formatted';
    $('primaryCaptionTitle').textContent='인식 자막';
    currentSource=-2;loadingAudio=false;follow=false;selectionDirty=false;observations=[];lastArrival=null;calibration=null;clockSamples=[];
    audioEnded=false;completionNotified=false;resultsShown=false;$('finalResult').open=false;$('finalTranscript').textContent='확정 결과 대기';
    $('clockText').textContent='00:00 / 00:00';$('seek').value=0;$('seek').max=1;$('sync').textContent='음원 준비 전';
    $('play').textContent=mode==='mic'?'녹음 시작':mode==='live'?'시작':'재생';$('runStatus').textContent=mode==='mic'?'녹음 대기':isLive()?'실행을 준비하세요':'기록을 불러오세요';$('runStatus').dataset.state='';
    const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent='실행';dd.textContent='선택 전';
    $('conditions').replaceChildren(dt,dd);$('history').replaceChildren();$('network').textContent='관측 기록 없음';
    renderMetrics();renderTable();renderCaption(0);drawWave();updateControls();
  }
  function changeMode(value){
    for(const name of ['replay','live','mic']){const tab=$(`${name}Tab`);tab.setAttribute('aria-selected',String(name===value));tab.tabIndex=name===value?0:-1;}
    if(mode===value)return;
    mode=value;clearRun();
    $('replaySetup').hidden=value!=='replay';$('liveSetup').hidden=value==='replay';
    $('micFields').hidden=value!=='mic';$('sourceSelect').hidden=value==='mic';$('sourceLabel').hidden=value==='mic';
    $('liveDataset').hidden=$('liveDatasetLabel').hidden=value==='mic'||!catalog?.datasets?.length;
    $('inputHelp').hidden=$('joinSetup').hidden=value==='mic';
    $('prepare').textContent=value==='mic'?'마이크 준비':'RP5 실행 준비';
    $('liveSetup').setAttribute('aria-labelledby',value==='mic'?'micTab':'liveTab');
    $('modeBadge').textContent=value==='mic'?'마이크':value==='live'?'RP5 라이브':'기록 재생';
    notice(value==='mic'?'장치를 선택한 뒤 마이크 준비를 누르세요.':value==='live'?'구성과 음원을 선택해 준비하세요.':'저장된 실행을 선택한 뒤 기록 불러오기를 누르세요.');
  }
  async function refreshDevices(){
    const select=$('deviceSelect'),previous=select.value;
    let devices=[];
    if(browserSelected()){
      $('deviceLabel').textContent='브라우저 입력 장치';
      if(microphoneAvailable(browser)){
        const listed=await navigator.mediaDevices.enumerateDevices();
        devices=[{id:'default',name:'브라우저 기본 마이크'},...listed
          .filter(d=>d.kind==='audioinput'&&d.deviceId&&d.deviceId!=='default'&&d.deviceId!=='communications')
          .map((d,i)=>({id:d.deviceId,name:d.label||`브라우저 마이크 ${i+1}`}))];
        notice('녹음 시작을 누르면 브라우저가 장치 사용 권한을 요청합니다.');
      }else notice('집 PC 브라우저에서 SSH 터널의 localhost 주소를 여세요.',true);
    }else{
      $('deviceLabel').textContent='RP5 입력 장치';
      devices=(await api('/api/devices')).devices;
      if(!devices.length)notice('RP5에서 녹음 장치를 찾지 못했습니다. 연결 후 장치 새로 확인을 누르세요.',true);
    }
    select.replaceChildren(...(devices.length?devices.map(d=>option(d.id,d.name)):[option('','입력 장치 없음')]));
    if(devices.some(d=>d.id===previous))select.value=previous;
    updateControls();
  }
  async function resetSelection(){
    // 종료가 실패하면 이전 실행을 유지해 재시도할 수 있게 한다.
    stopAudio();follow=false;epoch++;loadingAudio=false;selectionDirty=true;
    if(run?.can_stop){
      notice('이전 평가 종료 중입니다. 종료 확인 후 새 음원을 준비할 수 있습니다.');
      releaseBrowserCapture()?.close();
      await api('/api/stop',{id:run.id,...ticket(run.id)});
    }
    clearRun();await refreshCatalog();
    notice('선택이 변경되었습니다. RP5 실행 준비를 누르세요.');
  }
  function recordingOptions(){
    const select=$('runSelect'),selected=select.value,dataset=$('recordDataset').value;
    if(curated()){
      const groups=listenGroups();
      const models=Object.keys(catalog.recording_models).filter(key=>groups[key]);
      $('recordResearchLabel').hidden=!models.some(key=>modelInfo(key).research);
      const shown=models.filter(key=>!modelInfo(key).research||$('recordResearch').checked);
      select.replaceChildren(...(shown.length?shown.map(key=>option(key,modelInfo(key).title)):
        [option('','사용할 수 있는 대표 기록 없음')]));
      const preferred=shown.find(key=>modelInfo(key).preferred)||
        (shown.includes('edge')?'edge':shown[0]);
      select.value=shown.includes(selected)?selected:preferred||'';
      $('selectedRun').textContent=modelInfo(select.value)?.description||'';
      const primary=groups[select.value];
      const historyOptions=(group,id,match=()=>true)=>{
        const field=$(id),previous=field.value;
        const choices=group?[group.representative,...group.history].filter(match):[];
        field.replaceChildren(...choices.map(record=>option(record.id,
          record===group.representative?`대표 · ${record.title}`:record.title)));
        if(choices.some(r=>r.id===previous))field.value=previous;
      };
      historyOptions(primary,'historyRun');
      const first=selectedRecord(primary,'historyRun');
      const matches=record=>first&&first.pcm===record.pcm&&first.sources===record.sources;
      const alternate=$('peerSelect'),previous=alternate.value;
      const peers=shown.filter(key=>key!==select.value).map(key=>{
        const choice=option(key,modelInfo(key).title);
        choice.disabled=!matches(groups[key].representative);
        if(choice.disabled)choice.textContent+=' · 원음 조건 다름';
        return choice;
      });
      alternate.replaceChildren(option('','단일 기록'),...peers);
      alternate.value=peers.some(o=>o.value===previous&&!o.disabled)?previous:'';
      const second=groups[alternate.value];
      $('peerDescription').textContent=modelInfo(alternate.value)?.description||
        (peers.some(o=>o.disabled)?'원음 순서나 파일 사이 무음이 다른 기록은 함께 재생할 수 없습니다.':'');
      historyOptions(second,'historyPeer',matches);
      const hasPrimaryHistory=Boolean(primary?.history.length);
      const hasPeerHistory=Boolean(second&&[second.representative,...second.history].filter(matches).length>1);
      $('historyRun').hidden=$('historyRunLabel').hidden=!hasPrimaryHistory;
      $('peerHistoryField').hidden=!hasPeerHistory;
      $('recordHistory').hidden=!hasPrimaryHistory&&!hasPeerHistory;
      return;
    }
    $('recordModelLabel').textContent='저장된 실행';
    $('peerModelLabel').textContent='동시에 볼 기록';
    const runs=catalog.runs.filter(r=>!dataset||r.dataset===dataset);
    const name=r=>{
      const title=r.title||r.name.replace('results/optimization/opt3/','');
      const set=!dataset&&catalog.datasets?.find(row=>row.id===r.dataset);
      return set?`${title} · ${set.title}`:title;
    };
    select.replaceChildren(...(runs.length?runs.map(r=>option(r.id,name(r))):[option('','저장된 실행 없음')]));
    if(runs.some(r=>r.id===selected))select.value=selected;
    const alternate=$('peerSelect'), previous=alternate.value;
    alternate.replaceChildren(option('','단일 기록'),...runs.filter(r=>r.id!==select.value).map(r=>option(r.id,name(r))));
    alternate.value=runs.some(r=>r.id===previous&&r.id!==select.value)?previous:'';
    $('selectedRun').textContent=select.selectedOptions[0]?.textContent||'';
  }
  function profileOptions(preferred=$('profileSelect').value){
    const profiles=catalog.profiles.filter(p=>mode!=='mic'||p.microphone!==false);
    const showResearch=$('liveResearch').checked;
    const ordinary=profiles.filter(p=>{
      const model=profileModel(p.id);
      return !(model?.live_research??model?.research);
    });
    const visible=curated()?profiles.filter(p=>showResearch||ordinary.includes(p)||p.id===catalog.active?.profile):profiles;
    $('liveResearchLabel').hidden=!curated()||ordinary.length===profiles.length;
    const select=$('profileSelect');
    select.hidden=$('profileLabel').hidden=mode==='mic'&&visible.length===1;
    select.replaceChildren(...(visible.length?visible.map(p=>{
      const item=option(p.id,profileModel(p.id)?.title||p.title);
      if(curated()&&profileBlocked(p)){
        item.disabled=p.id!==catalog.active?.profile;
        item.textContent+=' · 장치 없음';
      }else if(curated()&&p.id==='listener_zipformer_b4_h0'&&catalog.hailo?.status==='last_failed'){
        item.textContent+=' · 최근 실행 실패';
      }
      return item;
    }):[option('','등록된 구성 없음')]));
    if(visible.some(p=>p.id===preferred&&(!curated()||!profileBlocked(p)||p.id===catalog.active?.profile))){
      select.value=preferred;
    }
    profileChanged();
  }
  async function refreshCatalog(){
    catalog=await api('/api/catalog');
    const datasets=catalog.datasets||[];
    const liveDatasets=datasets.filter(d=>d.live!==false);
    $('micTab').hidden=catalog.allow_microphone===false;
    const recordings=catalog.microphone_runs||[], saved=$('savedMic'), savedId=saved.value;
    $('micHistory').hidden=!recordings.length;
    const prompt=option('','녹음 선택');prompt.disabled=true;
    saved.replaceChildren(prompt,...recordings.map(r=>option(r.id,r.title)));
    saved.value=recordings.some(r=>r.id===savedId)?savedId:'';
    const replayDatasets=curated()?datasets.filter(d=>Object.keys(d.recordings).length):datasets;
    $('recordDataset').hidden=$('recordDatasetLabel').hidden=!replayDatasets.length;
    $('liveDataset').hidden=$('liveDatasetLabel').hidden=!liveDatasets.length||mode==='mic';
    for(const id of ['recordDataset','liveDataset']){
      const select=$(id),value=select.value;
      const options=(id==='recordDataset'?replayDatasets:liveDatasets)
        .map(d=>option(d.id,curated()?d.listening_title||d.title:d.title));
      if(id==='recordDataset'&&!curated())options.unshift(option('','전체 자료'));
      if(id==='recordDataset'&&curated()&&replayDatasets.some(d=>d.listening_category)){
        const groups=new Map();
        for(const [index,dataset] of replayDatasets.entries()){
          const label=dataset.listening_category||'기타 기록';
          if(!groups.has(label)){
            const group=document.createElement('optgroup');
            group.label=label;
            groups.set(label,group);
          }
          groups.get(label).append(options[index]);
        }
        select.replaceChildren(...groups.values());
      }else select.replaceChildren(...options);
      if([...select.options].some(o=>o.value===value))select.value=value;
      else if(id==='recordDataset'&&curated()){
        const current=Object.keys(catalog.recording_models)[0];
        const preferred=replayDatasets.find(d=>d.recordings[current]);
        if(preferred)select.value=preferred.id;
      }
    }
    recordingOptions();
    const joinable=curated()?catalog.runs.filter(r=>r.id===catalog.active?.id||r.id===run?.id):catalog.runs;
    $('joinSelect').replaceChildren(...(joinable.length?joinable.slice().reverse().map(r=>option(r.id,r.title||r.name.replace('results/optimization/opt3/',''))):[option('','참여할 실행 없음')]));
    profileOptions();
    updateControls();
    connection(true);
  }
  function profileChanged(){
    const profile=catalog?.profiles.find(p=>p.id===$('profileSelect').value);
    const dataset=catalog?.datasets?.find(d=>d.id===$('liveDataset').value);
    const select=$('sourceSelect'),selected=select.value;
    const sources=dataset?.sources||profile?.sources||[];
    const presets=sources.length===1?[]:[option('six','앞 6개 · 빠른 확인'),option('all','전체 목록 · 연속 입력')];
    select.replaceChildren(...presets,...sources.map((s,i)=>option(s.id,`${i+1}. ${s.reference.slice(0,36)}`)));
    if([...select.options].some(o=>o.value===selected))select.value=selected;
    const hailo=$('hailoStatus'), hw=catalog?.hailo;
    $('profileDescription').textContent=mode==='mic'?'':profileModel(profile?.id)?.description||'';
    const failed=hw?.last_failure||(hw?.status==='last_failed'?hw.reason:null);
    const failure=failed?.match(/Hailo infer \d+/)?.[0]||failed;
    const recent=failure?`Hailo H0 최근 실패 · ${failure}`:'';
    hailo.textContent=hw&&(profile?.requires_hailo||curated()&&$('liveResearch').checked)?
      (hw.status==='last_failed'?recent:[hw.reason,recent].filter(Boolean).join(' ')):'';
    hailo.title=hailo.textContent?[hw.reason,hw.last_failure].filter(Boolean).join(' '):'';
    hailo.dataset.state=hw?.status||'';
  }
  async function selectRun(id, peerId){
    clearRun();run={id};
    if(curated()&&!archiveSelection&&mode==='replay'){
      $('primaryCaptionTitle').textContent=modelInfo($('runSelect').value)?.title||'인식 자막';
    }
    notice(mode==='mic'?'마이크를 준비하고 있습니다.':'실행 정보와 원음을 불러오는 중입니다.');await poll(!peerId||mode!=='replay');
    if(mode==='replay'&&isMic())$('primaryCaptionTitle').textContent='마이크 녹음 자막';
    if(mode!=='replay'||!peerId)return;
    const other=await api(`/api/state?id=${encodeURIComponent(peerId)}`);
    if(!synchronizedAudio(run,other))throw Error('연결 PCM·음원 범위 또는 1배속 조건이 달라 동시 재생할 수 없습니다.');
    peer=other;
    formattedPeer=peer.events.some(e=>e.type==='caption_display');
    peerLiveSpacing=peer.events.some(e=>e.type==='caption_display'&&e.kind==='partial');
    $('primaryCaptionTitle').textContent=(!archiveSelection&&modelInfo($('runSelect').value)?.title)||catalog.runs.find(r=>r.id===id)?.title||'기준 자막';
    $('peerTitle').textContent=(!archiveSelection&&modelInfo($('peerSelect').value)?.title)||catalog.runs.find(r=>r.id===peerId)?.title||'비교 자막';
    $('peerCaption').hidden=false;
    await loadAudio(epoch);
    if(isHybrid(run)||isHybrid(peer)){
      $('replayStyle').value='continuous';$('replayStyle').onchange();
      notice('연속 문맥이 포함된 두 실행을 실제 발행 시간축에 표시합니다.');
    }else if(reviewing())selectReview(Math.max(0,currentSource));
    $('seek').max=reviewing()&&review?review.end:playbackEnd();
    renderConditions();
    renderCaption(position);
  }
  async function loadAudio(myEpoch){
    if(loadingAudio||buffer||!run?.audio)return;
    loadingAudio=true;
    try{
      const response=await fetch(`/api/audio?id=${encodeURIComponent(run.id)}`);
      if(!response.ok)throw Error((await response.json()).error);
      const decoded=await audioContext().decodeAudioData(await response.arrayBuffer());
      if(epoch!==myEpoch)return;
      buffer=decoded;updateControls();
      if(isHybrid(run))$('replayStyle').value='continuous';
      $('seek').max=playbackEnd();
      if(reviewing())selectReview(0);drawWave();
      notice(mode==='live'?'준비 완료. 시작을 누르면 3초 뒤 입력과 재생이 시작됩니다.':isMic()?'녹음 재생 준비 완료.':'음원 준비 완료. 재생하거나 원음 번호를 선택하세요.');
    }catch(e){if(epoch===myEpoch)notice(e.message,true);}finally{if(epoch===myEpoch)loadingAudio=false;}
  }
  function renderConditions(){
    if(!run)return;const fields=runConditions({...run,hasFormattedCaptions:formattedRun});
    if(peer){
      fields.unshift(['기준',$('primaryCaptionTitle').textContent]);
      fields.push(['비교',$('peerTitle').textContent],...runConditions({...peer,hasFormattedCaptions:formattedPeer}));
    }
    $('conditions').replaceChildren(...fields.flatMap(([k,v])=>{const dt=document.createElement('dt'),dd=document.createElement('dd');dt.textContent=k;dd.textContent=v;return[dt,dd];}));
  }
  function renderMetrics(){
    const summary=run?.summary;const pair=s=>s&&s.n?`${sec(s.p50)} / ${sec(s.p95)}`:'—';
    const micMetrics=isMic()||(!run&&mode==='mic');
    $('firstScope').textContent=micMetrics?'완료 VAD 구간 시작 → 텍스트 발행':'원음 시작 → 텍스트 발행';
    $('finalScope').textContent=micMetrics?'VAD/ASR 구간 끝 → 최종 결과':'파일 끝 → 최종 결과';
    $('sourceColumn').textContent=micMetrics?'구간':'원음';$('tableHelp').textContent=isLive()?run?.terminal?'기록 재생에서 원음·구간을 선택해 들을 수 있습니다.':'입력 중에는 위치를 이동할 수 없습니다. 종료 후 기록 재생에서 확인하세요.':isMic()?'완료된 발화 구간입니다. 구간 번호를 선택하면 녹음을 재생합니다.':reviewing()?'원음 번호를 선택하면 그 음원만 듣고 확정 결과에서 멈춥니다.':'원음 번호를 선택하면 해당 위치부터 재생합니다.';
    $('measurementScope').textContent=micMetrics?'첫 표시·4자 표시는 완료된 VAD/ASR 구간 시작 기준입니다. 최종 반환은 해당 구간 끝부터 최종 결과까지입니다. 녹음 시작부터 첫 발화까지의 무음은 포함하지 않습니다.':'첫 표시·4자 표시는 원음 파일 시작 기준입니다. 성공 호출 중 한 원음에만 귀속된 표시를 집계합니다. 최종 반환은 파일 입력 끝부터 마지막으로 겹치는 최종 결과까지입니다.';
    $('tableTitle').textContent=micMetrics?'완료된 발화 구간별 지연':'원음별 지연';$('referenceColumn').textContent=micMetrics?'확정 전사':'정답';
    $('firstMetric').textContent=pair(summary?.first_s);$('fourMetric').textContent=pair(summary?.first4_s);$('finalMetric').textContent=sec(summary?.file_end_s?.p95);
    $('cerMetric').textContent=run?.score?.cer!=null?`${(run.score.cer*100).toFixed(2)}%`:run?.terminal||(isMic()&&!run.input.reference)?'미측정':run?'평가 대기':'—';
    $('cerDetail').textContent=run?.score?`치환 ${run.score.substitutions} · 삭제 ${run.score.deletions} · 삽입 ${run.score.insertions} / 정답 ${run.score.reference_characters}자`:isMic()?'입력한 정답이 있을 때 녹음 전체를 종료 후 채점':'전체 입력 배출 후 확정 전사만 채점';
    $('coverage').textContent=summary?`관측 수 / 전체 ${isMic()?'구간':'원음'} · 첫 표시 ${summary.first_s.n}/${run.sources.length} · 4자 ${summary.first4_s.n}/${run.sources.length}`:run?'입력 처리가 끝나면 전체 측정값을 표시합니다.':'실행을 불러오면 측정값을 확인할 수 있습니다.';
    $('failures').textContent=`실패 ${run?.failed_calls??'—'} · 최종 우선 취소 ${run?.cancelled_calls??0} · 입력 드롭 ${run?.dropped_chunks??'—'}`;
    for(const id of ['firstMetric','fourMetric','finalMetric','cerMetric'])$(id).dataset.empty=String(['—','미측정','평가 대기'].includes($(id).textContent));
    $('micTelemetry').hidden=!isMic();
    if(isMic()){
      const t=run.capture||{},d=run.device_status||{},format=run.input.browser_capture;
      const device=remoteRun()
        ?`트랙/Worklet ${format?.track_rate??'—'}/${format?.context_rate??'—'}Hz · 전송 최대 ${micInFlight??'—'}/4 · RP5 입력 큐 최대 ${t.capture_queue_peak_chunks??'—'}/4 · 재정렬/중복 ${t.browser_reordered_chunks??'—'}/${t.browser_duplicate_chunks??'—'}`
        :`하드웨어 넘침 ${t.hardware_overruns??'—'}`;
      $('micTelemetry').textContent=`입력 ${sec(t.captured_frames==null?null:t.captured_frames/16000)} · 레벨 ${t.rms_dbfs==null?'—':t.rms_dbfs.toFixed(1)+' dBFS'} · 드롭 ${t.dropped_chunks??'—'}청크 · 클리핑 ${t.clipped_samples??'—'}샘플 · ${device} · CPU ${d.cpu0_freq_khz==null?'—':Math.round(d.cpu0_freq_khz/1000)+'MHz'} · 온도 ${d.temperature_mc==null?'—':(d.temperature_mc/1000).toFixed(1)+'°C'} · 제한 플래그 ${d.current_limits??'—'}`;
    }
  }
  function highlightSource(){
    for(const tr of $('sourceRows').querySelectorAll('tr[data-index]')){
      const current=Number(tr.dataset.index)===currentSource;tr.classList.toggle('current',current);
      tr.querySelector('button')?.setAttribute('aria-current',String(current));
    }
  }
  function renderTable(){
    const rows=run?.summary?.rows || (run?.sources||[]);const sorted=[...rows];const key=$('sort').value;
    if(!rows.length){const tr=document.createElement('tr'),td=document.createElement('td');td.colSpan=6;td.className='table-empty';td.textContent=run?.terminal?'표시할 원음·발화 구간이 없습니다.':run?'완료된 구간을 기다리고 있습니다.':'실행을 불러오면 원음별 측정값이 표시됩니다.';tr.append(td);$('sourceRows').replaceChildren(tr);return;}
    if(key!=='start')sorted.sort((a,b)=>(b[key]??-1)-(a[key]??-1));
    $('sourceRows').replaceChildren(...sorted.map(row=>{
      const tr=document.createElement('tr');const index=run.sources.findIndex(s=>s.id===row.id);
      tr.dataset.index=index;
      const values=[String(index+1).padStart(2,'0'),isMic()?row.final_hypothesis||'표시 없음':row.reference,sec(row.first_s),sec(row.first4_s),sec(row.file_end_s),sec(row.max_growth_gap_s)];
      for(const text of values){const td=document.createElement('td');td.textContent=text;tr.append(td);}
      if(mode==='replay'){const button=document.createElement('button');button.className='source-play';button.textContent=values[0];button.setAttribute('aria-label',`${isMic()?'구간':'원음'} ${index+1} 재생`);tr.firstElementChild.replaceChildren(button);}
      tr.title=row.ambiguous_final?'최종 구간이 원음 경계를 넘습니다. 원음별 CER는 계산하지 않습니다.':row.id;
      tr.onclick=()=>{if(mode==='replay'&&buffer&&!busy){if(reviewing())selectReview(index);else position=Math.max(0,row.start/16000-.3);playAudio(position);audioContext().resume();lastEventKey='';renderCaption(position);}};
      return tr;
    }));
    highlightSource();updateControls();
  }
  function renderCaption(at){
    const sources=run?.sources||[];
    let sourceIndex=reviewing()&&review?review.index:sources.findIndex(s=>s.start/16000<=at&&at<s.end/16000);
    if(sourceIndex<0&&sources.length&&at>=sources.at(-1).end/16000)sourceIndex=sources.length-1;
    const source=sources[sourceIndex];
    if(sourceIndex!==currentSource||!run){currentSource=sourceIndex;$('referenceText').textContent=source?.reference||(sources.length?'원음 사이의 무음 구간입니다.':mode==='mic'?'정답을 입력하면 녹음 종료 후 CER를 계산합니다.':'음원을 불러오면 정답이 표시됩니다.');$('referenceText').classList.toggle('muted',!source);$('sourceTag').textContent=source?`${sourceIndex+1} / ${sources.length}`:'—';$('sourceName').textContent=source?.id||'';
      highlightSource();
    }
    if(isMic()){$('referenceText').textContent=run.input.reference||'자유 발화 · 정답 미입력';$('sourceName').textContent=`RP5 · ${run.input.device}`;$('sourceTag').textContent='마이크';}
    const horizon=isLive()&&follow?Infinity:at;
    const formatEnabled=formattedRun||formattedPeer;
    $('captionViewLabel').hidden=!formatEnabled;
    $('captionViewLive').hidden=$('captionViewLive').disabled=!(runLiveSpacing||peerLiveSpacing);
    if(runLiveSpacing&&!captionViewChosen)$('captionView').value='live';
    const mixedLive=peer&&$('captionView').value==='live'&&runLiveSpacing!==peerLiveSpacing;
    const mixed=peer&&(mixedLive||formattedRun!==formattedPeer);
    $('captionViewStatus').hidden=!run?.audio||(formatEnabled&&!mixed);
    const formatNote=mixedLive?(runLiveSpacing?'기준에 실시간 띄어쓰기':'비교에 실시간 띄어쓰기'):
      mixed?(formattedRun?'비교는 저장 자막':'기준은 저장 자막'):
      isHybrid(run)||isHybrid(peer)?'저장 자막':'원본 전사';
    if($('captionViewStatus').textContent!==formatNote)$('captionViewStatus').textContent=formatNote;
    const formatted=formatEnabled&&$('captionView').value;
    const runningContext=run?.settings?.partial_mode==='continuous';
    const transducer=run?.kind==='transducer_paced_replay';
    const policy=formattedRun?formatted:false;
    const defer=run?.settings?.defer_provisional_punctuation;
    const steadyLive=mode==='live'&&follow;
    let presentation=steadyLive&&livePresentation;
    if(!presentation||presentation.events!==events||presentation.count!==events.length||
       presentation.policy!==policy||presentation.runningContext!==runningContext||
       presentation.transducer!==transducer||presentation.defer!==defer){
      const timeline=captionPresentation(reviewing()&&review?review.events:events,horizon,policy);
      const candidates=timeline.filter(e=>e.published_s<=horizon&&isCaptionEvent(e));
      const shown=candidates.filter(e=>e.displayed);
      const continuous=runningContext||transducer?continuousCaption(candidates,defer,!runningContext,transducer):null;
      const finals=finalRecords(timeline,horizon);
      const active=continuous?continuous.last:shown.at(-1);
      const changed=continuous?.change||active;
      const eventKey=changed?`${changed.job_id}:${changed.type}:${changed.display_published_s??changed.published_s}:${continuous?.text||''}`:'';
      const finalKey=finals.map(row=>`${row.job_id}:${row.display_published_s??''}`).join(',');
      presentation={events,count:events.length,policy,runningContext,transducer,defer,shown,continuous,finals,active,changed,eventKey,finalKey};
      if(steadyLive)livePresentation=presentation;
    }
    const {shown,continuous,finals,active:e,changed,eventKey,finalKey}=presentation;
    if(eventKey!==lastEventKey||!e){
      lastEventKey=eventKey;setCaption('hypothesis',(continuous&&e?continuous.text||'[빈 확정 전사]':null)||(e?.status==='failed'?'이 구간의 전사에 실패했습니다.':e?.hypothesis||(isLive()?'입력이 시작되면 자막이 표시됩니다.':'재생하면 자막이 표시됩니다.')));$('hypothesis').classList.toggle('muted',!e?.hypothesis);
      $('captionState').textContent=e?e.status==='failed'?'실패':e.type==='token'?'생성 중':phaseTitle(e):'대기';
      $('captionState').dataset.state=e?e.status==='failed'?'failed':e.type==='result'&&e.kind==='final'?'final':'partial':'waiting';
      const matches=e&&!isHybrid(run)?sources.filter(s=>e.start_frame<s.end&&e.end_frame>s.start):[];
      const captionScope=isHybrid(run)?'누적 자막':isMic()?'발화 구간 '+(e?.segment_id+1):'원음 '+(matches.map(s=>sources.indexOf(s)+1).join('·')||'—');
      $('captionTarget').textContent=e?`${captionScope} · 처리 ${e.start_frame/16000>=0?(e.start_frame/16000).toFixed(2):'—'}–${(e.end_frame/16000).toFixed(2)}초 · ${e.display_published_s!=null?'후처리':'RP5'} 발행 +${(e.display_published_s??e.published_s).toFixed(2)}초`:'';
    }
    if(finalKey!==historyKey||!run){
      historyKey=finalKey;
      $('finalTranscript').textContent=finals.map(e=>e.status==='failed'?'[전사 실패]':e.hypothesis||'[빈 전사]').join(' ')||'확정 결과 대기';
      $('history').replaceChildren(...finals.slice(-8).reverse().map(e=>{const div=document.createElement('div');div.className='history-row';const span=document.createElement('span'),p=document.createElement('p');span.textContent=`${clock(e.display_published_s??e.published_s)} · 구간 ${e.segment_id+1} · ${e.status==='failed'?'실패':e.display_published_s!=null?'후처리':'확정'}`;p.textContent=e.hypothesis||(e.status==='failed'?'[전사 실패]':'[빈 전사]');div.append(span,p);return div;}));
    }
    if(reviewing()&&review&&reviewDone){
      setCaption('hypothesis',reviewTranscript(review,horizon,formatted));$('hypothesis').classList.remove('muted');
      $('captionState').textContent='확정 전사';$('captionState').dataset.state='final';
      $('captionTarget').textContent=`원음 ${review.index+1}의 확정 결과${review.crossesBoundary?' · 원음 경계를 걸친 구간 포함':''}`;
    }
    renderPeer(horizon,formattedPeer?formatted:false);
    const domText=$('hypothesis').textContent;
    if(run&&changed&&domText!==lastDomText){
      const applied=performance.now()/1000;
      const captureToDom=mode==='mic'&&micClockOrigin!==null&&Number.isFinite(changed.end_frame)
        ?applied-micClockOrigin-Math.min(micFrames,changed.end_frame)/16000:null;
      if(captureToDom!==null)micLatency=captureToDom;
      observations.push({type:'dom_caption',mode,review_source:reviewing()?review?.index:null,
        job_id:changed.job_id,segment_id:changed.segment_id,revision:changed.revision??null,token_index:changed.token_index??null,
        published_s:changed.display_published_s??changed.published_s,browser_applied_s:applied,track_s:at,text:domText,
        capture_end_to_dom_s:captureToDom});
    }
    lastDomText=domText;
    if(!resultsShown&&((buffer&&at>=buffer.duration)||(isLive()&&follow&&run?.terminal))){resultsShown=true;$('finalResult').open=true;}
    const heard=source?shown.filter(r=>r.hypothesis&&r.status!=='failed'&&r.start_frame<source.end&&r.end_frame>source.start&&sources.filter(s=>r.start_frame<s.end&&r.end_frame>s.start).length===1):[];
    const first=heard.find(r=>r.hypothesis.trim()),four=heard.find(r=>Array.from(r.hypothesis).filter(c=>/[\p{L}\p{N}]/u.test(c)).length>=4);
    $('sourceTiming').textContent=source?`이 ${isMic()?'발화 구간':'원음'} · 첫 표시 ${sec(first?first.published_s-source.start/16000:null)} · 4자 ${sec(four?four.published_s-source.start/16000:null)}${mode==='live'?' · 현재 관측':''}`:'';
    const targets=e&&!isHybrid(run)?sources.filter(s=>e.start_frame<s.end&&e.end_frame>s.start):[];
    const late=!(reviewing()&&reviewDone)&&targets.length>0&&!(targets.length===1&&targets[0]===source);
    $('lateReference').hidden=!late||isMic();$('targetReference').textContent=late?targets.map(s=>s.reference).join(' / '):'';
  }
  function renderPeer(at,formatted){
    if(!peer)return;
    const ownReview=reviewing()?peerReview:null;
    const timeline=captionPresentation(ownReview?.events||peer.events,at,formatted);
    const shown=timeline.filter(e=>e.published_s<=at&&isCaptionEvent(e));
    const native=peer.kind==='transducer_paced_replay';
    const continuous=native||peer.settings?.partial_mode==='continuous';
    const row=continuous?continuousCaption(shown,false,native,native):null;
    const event=row?.last||shown.filter(e=>e.displayed).at(-1);
    const text=ownReview&&reviewDone?reviewTranscript(ownReview,at,formatted):
      row?.text||event?.hypothesis||'재생하면 자막이 표시됩니다.';
    const key=`${event?.job_id}:${event?.display_published_s}:${text}`;
    if(key===peerKey)return;
    peerKey=key;
    setCaption('peerText',text);
    $('peerStage').textContent=phaseTitle(event);
    $('peerTiming').textContent=event?`발행 +${sec(event.display_published_s??event.published_s)}`:'';
  }
  async function poll(withAudio=true){
    if(!run)return;const myEpoch=epoch,id=run.id,requestedCursor=cursor;
    try{
      const state=await api(`/api/state?id=${encodeURIComponent(id)}&cursor=${cursor}`);
      if(epoch!==myEpoch||requestedCursor!==cursor)return;
      const received=performance.now()/1000;for(const e of state.events){
        if(e.type==='caption_display'){
          formattedRun=true;
          runLiveSpacing ||= e.kind==='partial';
        }
        if(e.displayed){const t0=state.clock?.t0_monotonic_s;
          const extra=isLive()&&t0&&calibration?received+calibration.offset-t0-e.published_s:null;
          if(extra!=null)lastArrival=extra;
          observations.push({type:'received',job_id:e.job_id,segment_id:e.segment_id,revision:e.revision??null,token_index:e.token_index??null,event:e.type,published_s:e.published_s,browser_received_s:received,forwarding_estimate_s:extra});
        }
      }
      const becameReady=state.status==='ready'&&run.status!=='ready';
      events.push(...state.events);cursor=state.cursor;run=state;
      if(run.terminal)releaseBrowserCapture()?.close();
      if(isLive()&&follow&&state.events.length)renderCaption(nowPosition());
      const names={preparing:'모델 준비·워밍업 중',ready:'준비 완료',replaying:isMic()?'마이크 입력·추론 중':audioEnded?'음원 종료 · 추론 결과 대기':'1배속 입력·추론 중',draining:'입력 종료 · 남은 추론 처리 중',completed:'추론 완료 · 결과 보존',failed:'실패 기록 있음',interrupted:'중단됨'};
      $('runStatus').textContent=names[run.status]||run.status;$('runStatus').dataset.state=run.status;connection(true);
      if(mode==='mic')$('play').textContent=run.terminal?'녹음 재생':'녹음 시작';
      if(mode==='mic'&&becameReady)notice('녹음 시작을 누르세요.');
      if(catalog.active?.id===run.id&&!run.can_stop)catalog.active=null;
      updateControls();
      if(!run.terminal&&['blocked','failed'].includes(run.guard))notice('평가가 중단되었습니다. 실행 기록과 제한 상태를 확인하세요.',true);
      renderConditions();renderMetrics();if(run.error)notice(run.error.message||String(run.error),true);
      const key=`${run.sources.length}:${Boolean(run.summary)}:${$('sort').value}`;if(key!==tableKey){tableKey=key;renderTable();}
      if(withAudio&&run.audio&&!buffer&&!selectionDirty&&(!isMic()||run.terminal))await loadAudio(myEpoch);
      if(isLive()&&run.terminal&&follow&&!completionNotified){completionNotified=true;if(!run.error)notice(isMic()?'입력이 종료되었습니다. 결과를 확인하거나 녹음 재생을 누르세요.':'추론이 종료되었습니다. 확정 전사와 측정값을 확인하세요.');await refreshCatalog();}
    }catch(e){if(epoch===myEpoch){connection(false);notice(e.message,true);}}
  }
  async function playBrowserMic(){
    const id=run.id, access=ticket(id);
    if(!access.microphone_token)throw Error('이 브라우저에서 준비한 마이크 입력만 시작할 수 있습니다.');
    let started=false;
    const end=request=>api('/api/finish',{id,...access,...request});
    try{
      browserCapture=await openBrowserMic(browser,{
        device:$('deviceSelect').value,seconds:Number($('micDuration').value),
        start:async format=>{
          await calibrate();
          await api('/api/start',{id,...access,browser_capture:{
            ...format,clock_offset_s:calibration.offset,clock_rtt_s:calibration.rtt,
          }});
          started=true;
        },
        transmit:async (packet,signal)=>{
          const r=await fetch(`/api/microphone?id=${encodeURIComponent(id)}`,{
            method:'POST',headers:{'Content-Type':'application/octet-stream','X-Microphone-Token':access.microphone_token},
            body:packet,signal,
          });
          const value=await r.json();
          if(!r.ok)throw Error(value.error||`HTTP ${r.status}`);
          return value;
        },
        finish:frame=>end({frame}),
        observe:row=>{
          if(row.type==='microphone_produced'){
            micFrames=row.frame+row.frames;
            micClockOrigin??=row.captured_s-micFrames/16000;
          }
          if(row.type==='microphone_chunk'){
            micRtt=row.ack_s-row.sent_s;micInFlight=row.max_in_flight;
            micUpload=calibration?row.received_rp5_s-calibration.offset-row.captured_s:null;
            row.upload_estimate_s=micUpload;
          }
          observations.push(row);
        },
        failed:async error=>{
          browserCapture=null;
          notice(error.message,true);
          if(started)await end({error:error.message.slice(0,160)}).catch(()=>{});
        },
      });
      follow=true;notice('현재 브라우저 마이크가 입력을 보내고 있습니다.');
    }catch(error){
      const message=error.name==='NotAllowedError'
        ?'브라우저 마이크 권한을 허용한 뒤 다시 준비하세요.':error.message.slice(0,160);
      if(started)await end({error:message}).catch(()=>{});
      else await api('/api/stop',{id,...access,microphone_error:message}).catch(()=>{});
      throw Error(message);
    }
  }
  async function play(){
    if(mode==='mic'){
      if(run.terminal){await openMicRecording(run.id);return play();}
      if(remoteRun())return playBrowserMic();
      await calibrate();if(!run.clock){await api('/api/start',{id:run.id});}follow=true;notice('마이크 입력이 시작됩니다. RP5에 연결한 마이크에 말하세요.');return;
    }
    if(!buffer)return;const myEpoch=epoch;await audioContext().resume();if(epoch!==myEpoch)return;
    if(mode==='replay'){
      if(playing){stopAudio();$('play').textContent='이어 듣기';}
      else{if(reviewing()&&review){if(reviewDone)selectReview(review.index);playAudio(position);}else{playAudio(position>=playbackEnd()?0:position);}}
      return;
    }
    if(playing){notice('라이브 입력은 계속 진행됩니다. 소리만 끄려면 음량을 0으로 조절하세요.');return;}
    await calibrate();if(epoch!==myEpoch)return;let start=run.clock?.t0_monotonic_s||run.scheduled?.start_monotonic_s;
    if(!start){const planned=await api('/api/start',{id:run.id});if(epoch!==myEpoch)return;start=planned.start_monotonic_s;}
    const until=start-(performance.now()/1000+calibration.offset);
    follow=true;playAudio(Math.max(0,-until),Math.max(0,until));
    observations.push({type:'play',server_origin_s:start,offset_s:baseOffset,context_start_s:baseContext,calibration});
    $('play').textContent='라이브 청취 중';notice(until>0?'시작 예약 완료. 음성과 RP5 입력을 같은 시간축으로 시작합니다.':'진행 중인 평가에 합류했습니다. 앞부분은 기록 재생에서 확인하세요.');
  }
  function drawWave(){
    const canvas=$('wave'),width=Math.max(1,canvas.clientWidth),height=58;canvas.width=width*devicePixelRatio;canvas.height=height*devicePixelRatio;
    const c=canvas.getContext('2d');c.scale(devicePixelRatio,devicePixelRatio);c.clearRect(0,0,width,height);
    if(isMic()&&!buffer){const peak=run.capture?.peak||0;c.fillStyle='#555';c.fillRect(0,22,width*peak,14);return;}
    const data=buffer?.getChannelData(0),at=nowPosition(),ratio=buffer?Math.min(1,at/buffer.duration):0;
    for(let x=0;x<width;x+=4){let peak=.035;if(data){const a=Math.floor(x/width*data.length),b=Math.floor((x+4)/width*data.length);for(let i=a;i<b;i+=Math.max(1,Math.floor((b-a)/30)))peak=Math.max(peak,Math.abs(data[i]));}const h=Math.max(2,Math.min(50,peak*90));c.fillStyle=x<width*ratio?'#555':'#d5d5d5';c.fillRect(x,height/2-h/2,2,h);}
  }
  let lastDraw=0;
  function tick(ms){
    let at=nowPosition();const end=buffer?playbackEnd():0;
    if(playing&&buffer&&at>=buffer.duration&&!audioEnded){
      audioEnded=true;
      if(mode==='live'&&!run?.terminal){$('runStatus').textContent='음원 종료 · 추론 결과 대기';$('play').textContent='결과 대기';notice('음원 재생이 끝났습니다. 남은 추론 결과를 기다립니다.');}
    }
    if(playing&&reviewing()&&review&&at>=review.end){finishReview();at=position;}
    if(playing&&mode==='replay'&&!reviewing()&&at>=end){stopAudio();position=end;$('play').textContent='다시 듣기';}
    if(playing&&mode==='live'&&run?.terminal&&buffer&&at>=buffer.duration){stopAudio();$('play').textContent='추론 종료';}
    if(ms-lastDraw>80){lastDraw=ms;$('clockText').textContent=`${clock(Math.min(at,buffer?.duration||0))} / ${clock(buffer?.duration||0)}${mode==='live'&&audioEnded&&!run?.terminal?` · 결과 대기 ${sec(at-buffer.duration)}`:''}`;$('seek').value=at;renderCaption(at);drawWave();
      if(mode==='mic')$('clockText').textContent=run?.terminal?`녹음 ${clock(run.audio?.duration_s||0)} · 결과 보존`:`${clock(at)} / 최대 ${clock(run?.input?.duration_limit_s||0)}`;
      if(isLive()&&calibration){const serverNow=performance.now()/1000+calibration.offset;const origin=run?.clock?.t0_monotonic_s||run?.scheduled?.start_monotonic_s;
        const drift=origin&&playing?at-(serverNow-origin):null;
        $('sync').textContent=`왕복 ${(calibration.rtt*1000).toFixed(0)}ms · 재생 차이 ${drift==null?'—':`${(drift*1000).toFixed(0)}ms`}`;
        const ms=value=>value==null?'—':`${(value*1000).toFixed(0)}ms`;
        $('network').textContent=remoteRun()
          ?`시계 확인 왕복 ${ms(calibration.rtt)} · 블록 왕복 ${ms(micRtt)} · 수집→RP5 추정 ${ms(micUpload)} · 음향 프레임 끝→자막 적용 추정 ${ms(micLatency)}`
          :`서버 발행→브라우저 수신 추정 ${lastArrival==null?'—':sec(lastArrival)} · 왕복/2 ${(calibration.rtt*500).toFixed(0)}ms (시계 추정 참고, 편도 실측 아님)`;
      }else $('sync').textContent=buffer?(reviewing()?'원음별 확인 · 측정값은 원래 연속 입력 기준':'실측 시간축 재생 · 네트워크 지연 제외'):'음원 준비 전';
    }
    requestAnimationFrame(tick);
  }
  function action(fn){return async(...args)=>{
    if(busy)return;busy=true;updateControls();
    try{await fn(...args);}catch(e){notice(e.message,true);}finally{busy=false;updateControls();}
  };}
  function showArchive(selection){
    archiveSelection=selection;
    $('archiveSelection').hidden=!selection;
    $('recordPicker').hidden=Boolean(selection);
    const recording=(catalog.microphone_runs||[]).find(r=>r.id===selection?.id);
    $('savedMic').value=recording?.id||'';
    if(selection){
      $('archiveLabel').textContent=recording?'선택한 마이크 녹음':'선택한 실험 기록';
      $('archiveNames').textContent=[selection.id,selection.other].filter(Boolean).map(id=>{
        const record=[...catalog.runs,...(catalog.microphone_runs||[])].find(r=>r.id===id);
        return record?.title||record?.name||id;
      }).join(' / ');
    }
  }
  async function openMicRecording(id){
    changeMode('replay');
    showArchive({id});
    await selectRun(id);
  }
  function openRepresentatives(id,other){
    for(const dataset of catalog.datasets){
      const keyFor=runId=>Object.keys(dataset.recordings).find(key=>dataset.recordings[key].representative.id===runId);
      const primary=keyFor(id),secondary=other&&keyFor(other);
      if(!primary||other&&(!secondary||secondary===primary))continue;
      if(secondary){
        const before=dataset.recordings[primary].representative,after=dataset.recordings[secondary].representative;
        if(before.pcm!==after.pcm||before.sources!==after.sources)continue;
      }
      showArchive(null);$('recordDataset').value=dataset.id;
      $('recordResearch').checked ||= Boolean(modelInfo(primary).research||modelInfo(secondary)?.research);
      for(const field of ['historyRun','historyPeer'])$(field).value='';
      recordingOptions();
      $('runSelect').value=primary;
      recordingOptions();
      $('peerSelect').value=secondary||'';
      recordingOptions();
      return true;
    }
    return false;
  }
  function changeRecording(){
    if(curated()||isMic())clearRun();
    recordingOptions();
    updateControls();
  }
  $('replayTab').onclick=action(()=>changeMode('replay'));
  $('liveTab').onclick=action(async()=>{
    changeMode('live');await refreshCatalog();
    if(catalog.active){
      $('profileSelect').value=catalog.active.profile;
      if(catalog.active.dataset)$('liveDataset').value=catalog.active.dataset;
      profileChanged();$('sourceSelect').value=catalog.active.selection;
      await selectRun(catalog.active.id);
    }
  });
  $('micTab').onclick=action(async()=>{
    if(mode==='mic')return;
    changeMode('mic');await refreshCatalog();
    if(catalog.active?.selection==='microphone')$('microphoneSource').value=catalog.active.microphone_source||'alsa';
    await refreshDevices();
    if(catalog.active?.selection==='microphone'){
      await selectRun(catalog.active.id);
      $('profileSelect').value=catalog.active.profile;follow=Boolean(run.clock);await calibrate();
    }else if(catalog.active)notice('다른 WAV 평가가 실행 중입니다. 종료 후 마이크를 준비하세요.');
  });
  $('savedMic').onchange=action(()=>openMicRecording($('savedMic').value));
  for(const id of ['replayTab','liveTab','micTab'])$(id).onkeydown=event=>{
    if(busy)return;
    const tabs=['replayTab','liveTab','micTab'].filter(tab=>!$(tab).hidden),index=tabs.indexOf(id);
    const target=event.key==='ArrowRight'?(index+1)%tabs.length:event.key==='ArrowLeft'?(index+tabs.length-1)%tabs.length:event.key==='Home'?0:event.key==='End'?tabs.length-1:null;
    if(target===null)return;event.preventDefault();for(const tab of tabs)$(tab).tabIndex=tab===tabs[target]?0:-1;$(tabs[target]).focus();
  };
  $('runSelect').onchange=()=>{$('historyRun').value='';$('historyPeer').value='';changeRecording();};
  $('captionView').onchange=()=>{captionViewChosen=true;lastEventKey='';peerKey='';historyKey=null;renderCaption(nowPosition());};
  $('recordDataset').onchange=()=>{
    if(curated()){
      for(const id of ['runSelect','peerSelect','historyRun','historyPeer'])$(id).value='';
      $('recordHistory').open=false;
    }
    changeRecording();
  };
  $('recordResearch').onchange=changeRecording;
  $('peerSelect').onchange=()=>{if(curated()){$('historyPeer').value='';changeRecording();}};
  $('historyRun').onchange=changeRecording;
  $('historyPeer').onchange=changeRecording;
  $('backToModels').onclick=()=>{showArchive(null);changeRecording();};
  $('liveResearch').onchange=()=>profileOptions(catalog.active?.profile||$('profileSelect').value);
  $('profileSelect').onchange=action(async()=>{profileChanged();await resetSelection();});
  $('liveDataset').onchange=action(async()=>{profileChanged();await resetSelection();});
  $('sourceSelect').onchange=action(resetSelection);
  $('loadRun').onclick=action(()=>{const {id,other}=replaySelection();return selectRun(id,other);});$('play').onclick=action(play);
  $('joinRun').onclick=action(async()=>{await selectRun($('joinSelect').value);if(run.terminal){const id=run.id;changeMode('replay');if(curated())showArchive({id});await selectRun(id);}});
  $('prepare').onclick=action(async()=>{
    const request={profile:$('profileSelect').value,selection:$('sourceSelect').value};
    if(mode==='mic')request.microphone={
      source:$('microphoneSource').value,
      ...(browserSelected()?{}:{device:$('deviceSelect').value}),
      seconds:Number($('micDuration').value),reference:$('micReference').value,
    };
    else if($('liveDataset').value)request.dataset=$('liveDataset').value;
    const r=await api('/api/launch',request);
    browserTicket=r.microphone_token?{id:r.id,value:r.microphone_token}:null;
    await refreshCatalog();await selectRun(r.id);
  });
  $('microphoneSource').onchange=action(async()=>{await resetSelection();await refreshDevices();});
  $('refreshDevices').onclick=action(refreshDevices);
  for(const id of ['deviceSelect','micDuration'])$(id).onchange=action(resetSelection);
  $('finishMic').onclick=action(async()=>{
    if(remoteRun()){
      await releaseBrowserCapture()?.stop();
    }else await api('/api/finish',{id:run.id});
    $('finishMic').disabled=true;notice('마이크 입력을 종료하고 남은 추론을 기다립니다. 결과와 녹음은 보존됩니다.');
  });
  $('stopRun').onclick=action(async()=>{
    stopAudio();follow=false;epoch++;loadingAudio=false;selectionDirty=true;notice('평가 종료 중입니다.');
    releaseBrowserCapture()?.close();
    await api('/api/stop',{id:run.id,...ticket(run.id)});await refreshCatalog();await poll();notice('평가가 종료되었습니다. 기록은 보존되며 다시 준비할 수 있습니다.');
  });
  $('replayStyle').onchange=()=>{if(!buffer)return;if(isHybrid(run)||isHybrid(peer))$('replayStyle').value='continuous';const index=Math.max(0,currentSource);stopAudio();if(reviewing())selectReview(index);else{review=null;reviewDone=false;$('play').textContent='재생';$('seek').min=0;$('seek').max=playbackEnd();lastEventKey='';renderCaption(position);updateControls();notice('원래 발행 시간축으로 연속 재생합니다.');}};
  $('nextSource').onclick=action(async()=>{if(!review||review.index+1>=run.sources.length)return;await audioContext().resume();selectReview(review.index+1);playAudio(position);});
  $('rewind').onclick=()=>{if(reviewing()&&review){selectReview(review.index);return;}stopAudio();position=0;lastEventKey='';renderCaption(0);$('play').textContent='재생';};
  $('seek').oninput=()=>{if(mode!=='replay')return;const was=playing;stopAudio();position=Number($('seek').value);reviewDone=false;lastEventKey='';if(was)playAudio(position);else $('play').textContent='재생';$('clockText').textContent=`${clock(Math.min(position,buffer?.duration||0))} / ${clock(buffer?.duration||0)}`;renderCaption(position);drawWave();};
  $('volume').oninput=()=>{if(gain)gain.gain.value=Number($('volume').value);};$('sort').onchange=renderTable;
  function saveMic(extension, content){
    const a=document.createElement('a');
    a.href=content===undefined?`/api/audio?id=${encodeURIComponent(run.id)}`:
      URL.createObjectURL(new Blob([content],{type:extension==='vtt'?'text/vtt':'text/plain'}));
    a.download=`microphone-${run.id}.${extension}`;
    a.click();
    if(content!==undefined)setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  }
  function micFinals(policy){
    return finalRecords(captionPresentation(events,Infinity,policy)).filter(e=>e.status==='success'&&e.hypothesis?.trim());
  }
  $('saveMicWav').onclick=()=>saveMic('wav');
  $('saveMicRaw').onclick=()=>saveMic('txt',micFinals('raw').map(e=>e.hypothesis).join('\n'));
  $('saveMicSpaced').onclick=()=>saveMic('txt',micFinals('live').map(e=>e.hypothesis).join('\n'));
  $('saveMicVtt').onclick=()=>saveMic('vtt',captionVtt(micFinals('live'),run.capture?.captured_frames));
  $('download').onclick=()=>{const blob=new Blob([JSON.stringify({run:run?.id,mode,userAgent:navigator.userAgent,audioOutputLatency:context?.outputLatency??null,scope:'브라우저 수집 프레임, DOM 텍스트 적용 및 재생 추정 시각. 물리 ADC·화면·음향 출력 미측정.',observations},null,2)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=`listener-${run?.id||'session'}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);};
  window.addEventListener('resize',drawWave);
  window.addEventListener('pagehide',()=>releaseBrowserCapture()?.close());
  async function start(){
  await refreshCatalog().catch(e=>{connection(false);notice(e.message,true);});
  if(catalog?.profiles.length&&!catalog.active&&!catalog.runs.length&&!catalog.microphone_runs?.length&&
     catalog.datasets?.some(d=>d.live!==false))changeMode('live');
  setInterval(()=>{
    if(!isLive()||busy||!run||run.terminal||pollInFlight)return;
    const now=performance.now();
    if(now<nextBackgroundPoll)return;
    nextBackgroundPoll=now+(follow?120:300);
    pollInFlight=poll().finally(()=>{pollInFlight=null;});
  },60);
  setInterval(()=>{if(isLive()&&(playing||follow))synchronize().catch(()=>{});},5000);
  requestAnimationFrame(tick);
  }
  return {start, selectRun, pause:()=>{if(!isLive()&&playing){stopAudio();$('play').textContent='이어 듣기';}},
    open: action(async (id, other, sourceId) => {
    changeMode('replay');
    if(!id)return;
    if(curated()){
      if(!openRepresentatives(id,other))showArchive({id,other});
    }
    else{$('recordDataset').value='';recordingOptions();$('runSelect').value=id;recordingOptions();$('peerSelect').value=other||'';}
    await selectRun(id,other);
    const index=sourceId?run.sources.findIndex(row=>row.id===sourceId):-1;
    if(index>=0&&reviewing())selectReview(index);
    else if(index>=0){position=run.sources[index].start/16000;$('seek').value=position;renderCaption(position);}
  })};
}
