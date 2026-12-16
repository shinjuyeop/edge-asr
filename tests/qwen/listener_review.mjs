import test from 'node:test';
import {comparableRepresentatives} from '../../src/edge_asr/viewer/web/studio.mjs';
import assert from 'node:assert/strict';
import {createListener, runConditions, synchronizedAudio} from '../../src/edge_asr/viewer/web/listener.mjs';
import {sourceReview, reviewTranscript} from '../../src/edge_asr/viewer/web/review.mjs';
import {captionPresentation, captionVtt, continuousCaption} from '../../src/edge_asr/viewer/web/captions.mjs';
import {PcmResampler, pcm16} from '../../src/edge_asr/viewer/web/pcm-resampler.mjs';
import {pcmPacket} from '../../src/edge_asr/viewer/web/browser-mic.mjs';
const sources=[{id:'a',start:0,end:32000,reference:'첫 문장'},{id:'b',start:32000,end:64000,reference:'다음 문장'}];
const event=(job,start,end,at,text,extra={})=>({job_id:job,segment_id:job,start_frame:start,end_frame:end,published_s:at,hypothesis:text,type:'result',kind:'final',status:'success',displayed:true,...extra});
const events=[event(0,0,16000,1.5,'첫'),event(1,16000,32000,3.2,'문장',{displayed:false}),event(2,32000,64000,4.5,'다음 문장')];

test('browser PCM keeps the same sample clock across render blocks and flushes its tail',()=>{
 for(const rate of [16000,44100,48000]){
  const input=Float32Array.from({length:rate+123},(_,i)=>0.6*Math.sin(2*Math.PI*1000*i/rate));
  function convert(block){
   const resampler=new PcmResampler(rate), output=[];
   const emit=x=>output.push(pcm16(x));
   for(let i=0;i<input.length;i+=block)resampler.push([input.subarray(i,i+block)],emit);
   resampler.drain(emit,true);
   return output;
  }
  const fragmented=convert(128);
  assert.deepEqual(fragmented,convert(389));
  assert.equal(fragmented.length,Math.floor(input.length*16000/rate));
  assert.ok(Math.max(...fragmented.slice(320,1600))>19000);
 }
});

test('browser PCM attenuates aliases, mixes channels and uses little endian audio in the packet',()=>{
 const rate=48000, input=Float32Array.from({length:4800},(_,i)=>Math.sin(2*Math.PI*12000*i/rate));
 const out=[], convert=new PcmResampler(rate);
 convert.push([input],v=>out.push(v));
 assert.ok(Math.max(...out.slice(40,-40).map(Math.abs))<0.02);
 const one=new PcmResampler(16000), mono=[];
 one.push([new Float32Array([1,-1]),new Float32Array([0,0])],v=>mono.push(pcm16(v)));
 assert.deepEqual(mono,[16384,-16384]);
 const iv=new DataView(new ArrayBuffer(4));
 mono.forEach((v,i)=>iv.setInt16(i*2,v,true));
 const packet=pcmPacket(1280,2.5,iv.buffer), header=new DataView(packet.buffer);
 assert.equal(header.getUint32(0),1280);
 assert.equal(header.getFloat64(4),2.5);
 assert.deepEqual([...packet.slice(12)],[0,64,0,192]);
});

test('recording VTT uses confirmed audio coordinates and excludes padding',()=>{
 const rows=[event(0,0,40000,3,'가 < 나',{owned_start_frame:16000}),event(1,40000,50000,4,'끝')];
 assert.equal(captionVtt(rows,32000),'WEBVTT\n\n00:00:01.000 --> 00:00:02.000\n가 &lt; 나\n\n');
});

test('synchronized playback requires identical PCM and source coordinates on paced runs',()=>{
 const state={
  terminal:true,complete_input:true,audio:{sha256:'wave',frames:64000},
  input_pacing:'realtime',sources:sources.map(s=>({...s,audio_sha256:s.id})),
 };
 assert.equal(synchronizedAudio(state,{...state,kind:'hybrid_paced_replay'}),true);
 assert.equal(synchronizedAudio(state,{...state,input_pacing:'unpaced'}),false);
 assert.equal(synchronizedAudio(state,{...state,audio:{...state.audio,sha256:'other'}}),false);
 assert.equal(synchronizedAudio(state,{...state,sources:[...state.sources].reverse()}),false);
 assert.equal(synchronizedAudio(state,{...state,complete_input:false}),false);
});

test('decorated final becomes available only at its own clock and never replaces another revision',()=>{
 const raw=event(8,0,32000,2,'확정문장입니다',{revision:3});
 const polished={type:'caption_display',job_id:8,segment_id:8,revision:3,start_frame:0,end_frame:32000,raw_published_s:2,published_s:2.05,hypothesis:'확정 문장입니다.'};
 assert.equal(captionPresentation([raw,polished],2.01,true)[0].hypothesis,raw.hypothesis);
 assert.equal(captionPresentation([raw,polished],2.1,false)[0],raw);
 assert.equal(captionPresentation([raw,{...polished,revision:1}],3,true)[0],raw);
 assert.equal(captionPresentation([raw,polished],3,true)[0].display_published_s,2.05);
 const review=sourceReview(sources,[raw,polished],0);
 assert.equal(review.end,2.05);
 assert.equal(reviewTranscript(review,2.05,true),polished.hypothesis);
});

test('live spacing preserves new raw input, follows actual publication and clears on withdrawal',()=>{
 const part=(job,at,text)=>event(job,0,32000,at,text,{kind:'partial',segment_id:0,revision:job});
 const first=part(1,1,'오늘은날씨가');
 const update={...first,type:'caption_display',spacing_scope:'recent',hypothesis:'오늘은 날씨가',
               raw_published_s:1,published_s:1.05};
 const next=part(2,1.32,'오늘은날씨가좋아요');
 const empty={...part(3,1.64,''),displayed:false};
 const reset=part(4,1.96,'오늘은날씨');
 const final=event(5,0,32000,2.1,'오늘은날씨가좋아요',{segment_id:0,revision:5});
 const decorated={...final,type:'caption_display',hypothesis:'오늘은 날씨가 좋아요.',
                 raw_published_s:2.1,published_s:2.15};
 const events=[first,update,next,empty,reset,final,decorated];
 const text=(at,policy)=>continuousCaption(captionPresentation(events,at,policy)
   .filter(row=>row.published_s<=at),false,true,true).text;
 assert.equal(text(1.01,'live'),'오늘은날씨가');
 assert.equal(text(1.06,'live'),'오늘은 날씨가');
 assert.equal(text(1.4,'live'),'오늘은 날씨가좋아요');
 assert.equal(text(1.4,'formatted'),'오늘은날씨가좋아요');
 assert.equal(text(1.7,'live'),'');
 assert.equal(text(2.0,'live'),'오늘은날씨');
 assert.equal(text(2.16,'raw'),'오늘은날씨가좋아요');
 assert.equal(text(2.16,'formatted'),'오늘은 날씨가 좋아요.');
 assert.equal(text(2.16,'live'),'오늘은 날씨가 좋아요.');
 const number=part(6,3,'값은12 34');
 const spacedNumber={...number,type:'caption_display',spacing_scope:'recent',
                      hypothesis:'값은 12 34',raw_published_s:3,published_s:3.05};
 const corrected=part(7,3.32,'값은1234');
 assert.equal(captionPresentation([number,spacedNumber,corrected],3.4,'live').at(-1).hypothesis,
              '값은 1234');
});

test('next audio is excluded while delayed final and suppressed final remain reviewable',()=>{
 const copy=JSON.stringify({sources,events});const r=sourceReview(sources,events,0);
 assert.equal(r.audioEnd,2);assert.equal(r.end,3.2);assert.equal(r.events.length,2);
 assert.equal(reviewTranscript(r),'첫 문장');assert.equal(r.crossesBoundary,false);
 assert.equal(JSON.stringify({sources,events}),copy);
 const stale=event(99,0,32000,9,'오래된 확정',{stale_revision:true});
 const clean=sourceReview(sources,[...events,stale],0);
 assert.equal(reviewTranscript(clean),reviewTranscript(r));assert.equal(clean.end,r.end);
});
test('cross-source results are preserved whole and failed/absent finals are explicit',()=>{
 const r=sourceReview(sources,[event(4,16000,40000,4,'경계를 넘은 전사'),event(5,0,1000,1,null,{status:'failed'})],0);
 assert.equal(r.crossesBoundary,true);assert.equal(reviewTranscript(r),'[전사 실패] 경계를 넘은 전사');
 assert.equal(sourceReview(sources,[],1).end,4);assert.match(reviewTranscript(sourceReview(sources,[],1)),/없습니다/);
 assert.equal(sourceReview(sources,[],2),null);
});
function listenerFixture(catalog={runs:[],profiles:[]}) {
 const elements=new Map();const classes=()=>({add(){},remove(){},toggle(){}});
 class Element {
  constructor(){this.children=[];this.classList=classes();this.dataset={};this.value='';this.textContent='';this.clientWidth=100;this.selectedOptions=[];}
  get options(){return this.children;}
  replaceChildren(...v){this.children=v;this.value=v[0]?.value??'';} append(...v){this.children.push(...v);} setAttribute(){} querySelectorAll(){return [];} querySelector(){return null;}
  get firstElementChild(){return this.children[0];} getContext(){return {scale(){},clearRect(){},fillRect(){}};}
 }
 const get=id=>{if(!elements.has(id))elements.set(id,new Element());return elements.get(id);};get('replayStyle').value='source';get('volume').value='0.8';get('sort').value='start';
 let frame,pollRun;const starts=[];const ctx={currentTime:1,getOutputTimestamp(){return {contextTime:this.currentTime};},createGain(){return {gain:{},connect(){}};},createBufferSource(){return {connect(){},disconnect(){},stop(){},start(...args){starts.push(args);}};},resume:async()=>{},decodeAudioData:async()=>({duration:4,getChannelData(){return new Float32Array(64000);}})};
 const state={id:'fixture',sources,events,cursor:events.length,terminal:true,status:'completed',end_s:4.5,audio:{duration_s:4}};
 const fetch=async path=>({ok:true,json:async()=>path==='/api/catalog'?catalog:path==='/api/clock'?{received_s:10,sent_s:10}:structuredClone(state),arrayBuffer:async()=>new ArrayBuffer(0)});
 const listener=createListener({fetch,console,document:{getElementById:get,createElement:()=>new Element()},window:{addEventListener(){}},AudioContext:class{constructor(){return ctx;}},performance:{now:()=>0},devicePixelRatio:1,requestAnimationFrame(fn){frame=fn;},setTimeout(){},setInterval(fn,ms){if(ms===60)pollRun=fn;}});
 return {listener,get,ctx,state,starts,frame:ms=>frame(ms),pollRun:()=>pollRun()};
}

test('새 설치는 저장 기록이 없어도 바로 공식 샘플을 선택한다',async()=>{
 const sample={id:'zipformer-official-test-0',reference:'공식 예제'};
 const {listener,get}=listenerFixture({
  profiles:[{id:'listener_quickstart',title:'Edge ASR V1.3',sources:[sample]}],
  datasets:[{id:'official',title:'한국어 예제',sources:[sample]}],
  runs:[],microphone_runs:[],allow_browser_microphone:true,
 });
 await listener.start();
 assert.equal(get('liveSetup').hidden,false);
 assert.equal(get('sourceSelect').options.length,1);
 assert.equal(get('sourceSelect').value,sample.id);
 assert.equal(get('prepare').disabled,false);
 assert.equal(get('browserMicOption').hidden,false);
});

test('transport stops audio at boundary, waits for final, then advances on Next only',async()=>{
 const {listener,get,ctx,state,starts,frame,pollRun}=listenerFixture();
 await listener.start();await listener.selectRun('fixture');await get('play').onclick();
 assert.equal(starts.at(-1)[1],0);assert.equal(starts.at(-1)[2],2);
 ctx.currentTime=3.5;frame(100);assert.equal(get('play').textContent,'일시정지');assert.equal(get('referenceText').textContent,'첫 문장');
 ctx.currentTime=4.3;frame(200);assert.equal(get('play').textContent,'이 음원 다시 듣기');assert.equal(get('seek').value,3.2);assert.equal(get('hypothesis').textContent,'첫 문장');assert.equal(get('nextSource').disabled,false);
 await get('nextSource').onclick();assert.equal(get('seek').min,2);assert.equal(starts.at(-1)[1],2);assert.equal(starts.at(-1)[2],2);
 ctx.currentTime=7;frame(300);assert.equal(get('play').textContent,'이 음원 다시 듣기');assert.equal(get('nextSource').disabled,true);assert.equal(get('hypothesis').textContent,'다음 문장');
 get('rewind').onclick();assert.equal(get('seek').min,2);assert.equal(get('play').textContent,'재생');
 get('replayStyle').value='continuous';get('replayStyle').onchange();assert.equal(get('play').textContent,'재생');assert.equal(get('nextSource').hidden,true);assert.equal(get('seek').min,0);await get('liveTab').onclick();assert.equal(get('nextSource').hidden,true);
 // 원음이 끝난 라이브 입력은 늦은 final을 기다린 뒤 화면을 유지한다.
 state.terminal=false;state.status='replaying';state.events=[];state.cursor=0;state.clock={t0_monotonic_s:10};
 await listener.selectRun('fixture');await get('play').onclick();
 ctx.currentTime=11.5;frame(400);
 assert.equal(get('play').textContent,'결과 대기');assert.equal(get('runStatus').textContent,'음원 종료 · 추론 결과 대기');assert.equal(get('referenceText').textContent,'다음 문장');
 state.terminal=true;state.status='completed';state.events=[events.at(-1)];state.cursor=1;
 pollRun();await new Promise(resolve=>setImmediate(resolve));frame(500);
 assert.equal(get('play').textContent,'추론 종료');assert.equal(get('hypothesis').textContent,'다음 문장');assert.equal(get('referenceText').textContent,'다음 문장');

 await get('replayTab').onclick();
 const partial=event(6,0,16000,1,'오늘은날씨가',{kind:'partial',revision:1});
 const spaced={...partial,type:'caption_display',spacing_scope:'recent',
               raw_published_s:1,published_s:1.08,hypothesis:'오늘은 날씨가'};
 Object.assign(state,{kind:'transducer_paced_replay',settings:{},events:[partial,spaced],cursor:2});
 await listener.selectRun('fixture');
 get('seek').value=1.1;get('seek').oninput();
 assert.equal(get('captionView').value,'live');
 assert.equal(get('hypothesis').textContent,'오늘은 날씨가');
 get('captionView').value='formatted';get('captionView').onchange();
 assert.equal(get('hypothesis').textContent,'오늘은날씨가');

});

test('continuous captions keep completed context, accept corrections and reject stale/empty updates',()=>{
 const token=(job,index,text,extra={})=>event(job,0,32000,index/10,text,{segment_id:0,type:'token',kind:'partial',status:'provisional',token_index:index,...extra});
 const rows=[token(1,1,'한국'),token(1,2,'한글'),token(1,3,'한')];
 assert.equal(continuousCaption(rows).text,'한');
 rows.push(token(2,1,'한국어'),token(1,4,'낡은 문자'),event(3,0,32000,3,null,{segment_id:0,kind:'partial',status:'failed'}),event(3,0,32000,3.1,null,{segment_id:0,kind:'partial',status:'cancelled'}));
 assert.equal(continuousCaption(rows).text,'한국어');
 rows.push(event(4,0,32000,4,'첫 확정',{segment_id:0}),token(5,1,'지나간 토큰'));
 assert.equal(continuousCaption(rows).text,'첫 확정');
 rows.push(token(6,1,'다음 발화',{segment_id:1,start_frame:32000,end_frame:48000}));
 assert.equal(continuousCaption(rows).text,'첫 확정 다음 발화');
 assert.equal(continuousCaption(rows).last.kind,'partial');
 rows.push(event(7,32000,48000,5,'다음 확정',{segment_id:1}));
 assert.equal(continuousCaption(rows).text,'첫 확정 다음 확정');
});

test('punctuation finals preserve readable context and audible repeats remain distinct',()=>{
 const a=event(0,0,1000,1,'안 돼'),b=event(1,1000,2000,2,'안 돼');
 const empty=event(2,2000,3000,3,'.');
 const pending=event(3,3000,4000,4,'다음',{kind:'partial',status:'success'});
 const punctToken={...empty,type:'token',status:'provisional',token_index:1};
 assert.equal(continuousCaption([a,b,punctToken]).text,'안 돼 안 돼');
 assert.equal(continuousCaption([a,b,empty,pending]).text,'안 돼 안 돼 다음');
 assert.equal(reviewTranscript(sourceReview([{id:'x',start:0,end:5000}],[a,b,empty,pending],0)),'안 돼 안 돼 .');
});

test('raw final history includes suppressed finals once and ignores stale revisions',()=>{
 const final=event(4,0,1600,2,'확정',{segment_id:0,revision:6,displayed:false});
 const stale=event(9,0,1600,3,'옛날',{segment_id:0,revision:4});
 const r=sourceReview(sources,[final,final,stale],0);
 assert.equal(reviewTranscript(r),'확정');
});

test('conditions identify the recorded scheduler and optional PCM boundaries',()=>{
 for(const policy of ['latest','paced','headroom','headroom_followup','first_text']){
  const rows=Object.fromEntries(runConditions({settings:{partial_mode:'continuous',continuous_policy:policy}}));
  assert.match(rows['부분 요청'],new RegExp(policy+' · '));
  assert.equal(rows['첫 부분 PCM 상한'],undefined);assert.equal(rows['발화 재개 앞 문맥'],undefined);
 }
 const rows=Object.fromEntries(runConditions({settings:{partial_mode:'continuous',first_snapshot_cap_s:1.2,
  split_on_pause:true,onset_context_s:0.2,onset_context_max_gap_s:0.6,vad_min_silence_s:0.5}}));
 assert.match(rows['부분 요청'],/연속 정책 기록 없음/);assert.doesNotMatch(rows['부분 요청'],/최신 입력 우선/);
 assert.equal(rows['표시'],'기록 없음');assert.equal(rows['첫 부분 PCM 상한'],'1.2초');
 assert.equal(rows['쉼 경계 분할'],'사용');assert.equal(rows['발화 재개 앞 문맥'],'0.2초');
 assert.equal(rows['재개 문맥 적용 최대 공백'],'0.6초');assert.equal(rows['VAD 최소 무음'],'0.5초');
 assert.equal(rows['오디오 가속'],undefined);
});

test('continuous provisional punctuation waits for following text or the authoritative final',()=>{
 const event={type:'result',kind:'partial',status:'success',segment_id:0,job_id:1,revision:1,displayed:true,
   hypothesis:'“매일.”'};
 assert.equal(continuousCaption([event]).text,'“매일.”');
 assert.equal(continuousCaption([event],true).text,'“매일”');
 const next={...event,job_id:2,revision:2,type:'token',token_index:3,kind:'final',status:'provisional',hypothesis:'“매일.” 매일 3.14초?'};
 assert.equal(continuousCaption([event,next],true).text,'“매일.” 매일 3.14초');
 const final={...next,type:'result',status:'success'};
 assert.equal(continuousCaption([event,next,final],true).text,final.hypothesis);
 assert.equal(event.hypothesis,'“매일.”');
});

test('stored Seoul withdrawal and explicit empty closure preserve other rows',()=>{
 const final=event(179,0,1145600,71,'이전 확정',{segment_id:1});
 const before=event(180,1145600,1160000,72.575,'그분이',{segment_id:2,kind:'partial'});
 const blank=event(181,1145600,1164800,72.876,'',{segment_id:2,kind:'partial',displayed:false});
 const end=event(182,1145600,1171200,73.2,'',{segment_id:2,type:'segment_end',displayed:false,reason:'native_endpoint'});
 const next=event(183,1171200,1190400,74.477,'되게',{segment_id:3,kind:'partial'});
 assert.equal(continuousCaption([final,before],false,true).text,'그분이');
 const after=continuousCaption([final,before,blank],false,true);
 assert.equal(after.text,'이전 확정');assert.equal(after.change,blank);
 assert.equal(continuousCaption([before,blank,before]).text,'');
 assert.equal(continuousCaption([final,before,end,end,{...before,job_id:999},next],true).text,'이전 확정 되게');
 assert.equal(continuousCaption([final,before,blank,next],false,true).text,'되게');
 assert.equal(continuousCaption([final,before,next,{...before,job_id:190}],false,false,true).text,'이전 확정 되게');
 assert.equal(continuousCaption([before,{...end,reason:'eof'}]).text,'');
 const review=sourceReview([{id:'seoul',start:0,end:2000000}],[final,before,blank,end,next],0);
 assert.equal(reviewTranscript(review),'이전 확정');
 assert.ok(review.events.includes(end));
});

test('comparison defaults use official paced records with the same PCM and annotations',()=>{
 const keys=['v12','v11','duplicate','other','shifted','beam','failed','fast','missing'];
 const models=Object.fromEntries(keys.map(key=>[key,{research:key==='beam'}]));
 const recordings=Object.fromEntries(keys.map(key=>[key,{representative:{
   id:key==='duplicate'?'v12':key,pcm:key==='other'?'b':'a',sources:key==='shifted'?'z':'s'},
   history:[{id:'history'}]}]));
 const index=new Map(keys.filter(key=>key!=='missing').map(id=>[id,{
   id,status:id==='failed'?'failed':'completed',mode:id==='fast'?'unpaced':'realtime',metrics:{cer:{value:0}},
 }]));
 assert.deepEqual(comparableRepresentatives({recordings},models,index).map(r=>r.id),['v12','v11']);
});
