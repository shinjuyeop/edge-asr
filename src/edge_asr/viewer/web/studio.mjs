const METRICS=[
  ['cer','문자 오류율','%',2,100],['substitutions','치환','자',0],['insertions','삽입','자',0],
  ['deletions','삭제','자',0],['first_body','원음별 첫 본문 p95','초',3],['track_first','트랙 첫 본문','초',3],
  ['word_delay','단어 끝→표시 p95','초',3],['revision','자막 본문 수정','회',0],
  ['final_delay','원음 끝→확정 p95','초',3],['decode_p50','Decode p50','ms',2],['decode_p95','Decode p95','ms',2],
  ['decode_p99','Decode p99','ms',2],['rtf','고속 RTF','',3],['elapsed','공급·배출 시간','초',2],
  ['cpu','4코어 CPU','%',2],['rss','최대 RSS','MiB',1],['temperature','최고 온도','°C',1],['clock','평균 ARM 클럭','MHz',0],
];
const CONDITION_NAMES={pcm:'연결 PCM',sources:'원음 순서·정답·좌표',pacing:'공급 모드',
  input_chunk_ms:'PCM 공급 간격 (ms)',
  gap_s:'파일 사이 무음',cpu_max_khz:'CPU 상한',normalization:'CER 정규화',
  warmup_pcm:'워밍업 PCM',warmup_passes:'워밍업 호출 수',trace_native:'native 토큰 진단 기록'};
const STATUS={completed:'완료',failed:'실패',interrupted:'중단',summary:'요약 전용',unavailable:'원시 없음',unindexed:'색인 대기',
  preparing:'준비 중',ready:'준비',replaying:'실행 중'};
const MODE={realtime:'실제 1배속',unpaced:'고속'};
const PANELS=['overview','compare','listener','runs'];

export function comparableRepresentatives(set,models,index){
  const choices=[];
  let anchor;
  for(const [key,model] of Object.entries(models)){
    const record=set?.recordings?.[key]?.representative;
    const row=index.get(record?.id);
    if(model.research||!row||row.status!=='completed'||row.mode!=='realtime'||
       !Object.keys(row.metrics).length||!record.pcm||!record.sources)continue;
    anchor??=record;
    if(record.pcm===anchor.pcm&&record.sources===anchor.sources&&!choices.includes(row))choices.push(row);
  }
  return choices;
}

export function studio(listener, browser=globalThis) {
  const {document, fetch, URL, Blob, history, location}=browser;
  const $=id=>document.getElementById(id);
  let byId=new Map(), detailId, report, cerOrder=0, currentPanel, refreshing;
  let catalogSets=[],recordingModels={};
  const remembered={};
  function tag(name,text,className){
    const node=document.createElement(name);
    if(text!=null)node.textContent=text;
    if(className)node.className=className;
    return node;
  }
  function number(value,digits=2){
    return Number.isFinite(value)?value.toFixed(digits):'—';
  }
  const title=row=>row.title||row.name;
  const datasetNames={};
  const datasetName=key=>datasetNames[key]||key||'—';
  const label=row=>[row.stage,datasetName(row.dataset),title(row)].filter(x=>x&&x!=='—').join(' · ');
  const status=row=>STATUS[row.status]||row.status||'미확인';
  const date=row=>row.date||row.name.match(/20\d{6}/)?.[0]||'';
  const complete=row=>row.status==='completed'&&Object.keys(row.metrics).length>0;
  const listenable=row=>complete(row)&&row.mode==='realtime';
  const cell=(row,text,head=false,style)=>row.append(tag(head?'th':'td',text,style));
  const action=(text,fn,disabled=false)=>{
    const btn=tag('button',text,'small-button');
    btn.type='button';btn.disabled=disabled;btn.onclick=fn;return btn;
  };
  async function api(path) {
    const response=await fetch(path,{cache:'no-store'});
    if(!response.ok)throw Error(`HTTP ${response.status}`);
    return response.json();
  }
  function panel(name){
    if(!PANELS.includes(name))name='overview';
    if(currentPanel==='listener'&&name!=='listener')listener.pause();
    currentPanel=name;
    for(const key of PANELS)$(`${key}Panel`).hidden=key!==name;
    for(const btn of document.querySelectorAll('[data-panel]')){
      if(btn.dataset.panel===name)btn.setAttribute('aria-current','page');
      else btn.removeAttribute('aria-current');
    }
    history.replaceState(null,'',`#${name}`);
    if(name==='compare'||name==='runs')return refresh().catch(showError);
  }
  function showError(error){
    $('compareWarnings').textContent=`비교 자료를 읽지 못했습니다. ${error.message}`;
    if(!byId.size)$('runsCount').textContent='실험 색인에 연결할 수 없습니다.';
  }
  function options(select, values, placeholder){
    const previous=select.value;
    const all=[['',placeholder],...values];
    select.replaceChildren(...all.map(([key,text])=>{
      const option=tag('option',text);option.value=key;return option;
    }));
    if(all.some(([key])=>key===previous))select.value=previous;
  }
  function recent(){
    const sorted=[...byId.values()].sort((a,b)=>date(b).localeCompare(date(a))).slice(0,5);
    $('recentRuns').replaceChildren(...sorted.map(row=>{
      const li=tag('li');
      const info=tag('div');info.append(tag('strong',title(row)),tag('span',`${datasetName(row.dataset)} · ${status(row)}`));
      li.append(info,action('상세',()=>{panel('runs');inspect(row);}));
      return li;
    }));
    if(!sorted.length)$('recentRuns').append(tag('li','색인이 준비되면 최근 실행을 표시합니다.'));
  }
  function filters(){
    const choices=(key,name=x=>x)=>[...new Set([...byId.values()].map(row=>row[key]).filter(Boolean))].sort().map(x=>[x,name(x)]);
    options($('stageFilter'),choices('stage'),'모든 단계');
    options($('datasetFilter'),choices('dataset',datasetName),'모든 자료');
    options($('statusFilter'),choices('status',x=>STATUS[x]||x),'모든 상태');
    const sets=catalogSets.filter(set=>representatives(set).length>=2);
    const select=$('compareDataset'),previous=select.value;
    options(select,sets.map(set=>[set.id,set.title]),'전체 실험 기록');
    if(!select.dataset.initialized&&sets.length){
      const current=Object.keys(recordingModels)[0];
      select.value=(sets.find(set=>set.recordings[current])||sets[0]).id;
      select.dataset.initialized='true';
    }else if(previous&&!sets.some(set=>set.id===previous))select.value='';
    comparisonOptions();
  }
  function representatives(set){
    return comparableRepresentatives(set,recordingModels,byId);
  }
  function comparisonOptions(){
    const selected=catalogSets.find(set=>set.id===$('compareDataset').value);
    const usable=selected?representatives(selected):[...byId.values()].filter(complete);
    for(const id of ['compareBase','compareFirst','compareSecond']){
      options($(id),usable.map(row=>[row.id,label(row)]),id==='compareSecond'?'선택 안 함':'실행 선택');
    }
    if(selected&&usable.length>=2&&!$('compareBase').value&&!$('compareFirst').value){
      $('compareBase').value=usable[1].id;
      $('compareFirst').value=usable[0].id;
    }
  }
  function rows(){
    const needle=$('runSearch').value.trim().toLowerCase();
    const table=[...byId.values()].filter(row=>
      (!$('stageFilter').value||row.stage===$('stageFilter').value)&&
      (!$('datasetFilter').value||row.dataset===$('datasetFilter').value)&&
      (!$('statusFilter').value||row.status===$('statusFilter').value)&&
      (!needle||[row.title,row.name,row.model,row.stage].filter(Boolean).join(' ').toLowerCase().includes(needle)));
    if(cerOrder)table.sort((a,b)=>{
      const x=a.metrics.cer?.value,y=b.metrics.cer?.value;
      return x==null?(y==null?0:1):y==null?-1:cerOrder*(x-y);
    });
    $('runsCount').textContent=`실행 ${table.length} / ${items.length}`;
    $('studioRunRows').replaceChildren(...table.map(row=>{
      const tr=tag('tr');
      const name=tag('td');name.append(tag('strong',title(row)),tag('small',`${row.stage||''} ${datasetName(row.dataset)}`));
      tr.append(name);
      cell(tr,[row.role,row.model,row.quantization,MODE[row.mode],row.conditions.cpu_max_khz?`${row.conditions.cpu_max_khz/1e6}GHz`:''].filter(Boolean).join(' · ')||'—');
      const cer=row.metrics.cer?.value;
      cell(tr,cer==null?'—':`${number(cer*100)}%`);
      const state=tag('td',status(row),'studio-status');state.dataset.state=row.status;tr.append(state);
      const controls=tag('td');controls.append(action('상세',()=>inspect(row)));
      if(listenable(row))controls.append(action('듣기',()=>{panel('listener');listener.open(row.id);}));
      tr.append(controls);return tr;
    }));
    if(!table.length){const tr=tag('tr'),td=tag('td','조건에 맞는 기록이 없습니다.','table-empty');td.colSpan=5;tr.append(td);$('studioRunRows').append(tr);}
  }
  function refresh(){
    return refreshing??=loadIndex().finally(()=>{refreshing=null;});
  }
  async function loadIndex(){
    const [listed,catalog]=await Promise.all([api('/api/studio'),api('/api/catalog')]);
    catalogSets=catalog.datasets;recordingModels=catalog.recording_models||{};
    for(const set of catalog.datasets)datasetNames[set.id]=set.title;
    byId=new Map(listed.map(row=>[row.id,row]));
    for(const row of catalog.runs){
      if(!byId.has(row.id))byId.set(row.id,{...row,status:'unindexed',conditions:{},metrics:{}});
    }
    recent();filters();rows();
  }
  async function detail(id) {
    if(!remembered[id])remembered[id]=await api(`/api/inspect?id=${encodeURIComponent(id)}`);
    return remembered[id];
  }
  async function inspect(row){
    detailId=row.id;
    const section=$('runDetail');
    section.hidden=false;section.replaceChildren(tag('h3',title(row)),tag('p',row.name,'detail-path'));
    if(row.report){
      const link=tag('a','검증 보고서');link.href=`https://github.com/shinjuyeop/edge-asr/blob/main/${row.report}`;
      section.append(link);
    }
    const detail=await detailFor(row,section);
    if(!detail||detailId!==row.id)return;
    const lines=Object.entries(row.conditions).filter(([,value])=>value!=null);
    const models=Object.entries(detail.model_files||{}).map(([name,value])=>[
      name,[value.sha256,value.path].filter(Boolean).join(' · '),
    ]);
    const settings=Object.entries(detail.model_settings||{}).map(([key,value])=>[key,
      typeof value==='object'?JSON.stringify(value):value]);
    const info=tag('details');info.append(tag('summary','측정 조건·해시'));
    const list=tag('dl');for(const [key,value] of [...lines,
      ['커밋',row.source_commit],['worker SHA-256',detail.worker_sha256],['운영 가드',detail.guard?.status],
      ['NPU',row.npu],...settings,...models]){
      if(value==null)continue;
      list.append(tag('dt',CONDITION_NAMES[key]||key),tag('dd',String(value)));
    }
    info.append(list);section.append(info);
    const cases=[...detail.sources||[]];
    if(cases.length){
      const controls=tag('div',null,'case-controls'),sel=tag('select');sel.setAttribute('aria-label','사례 정렬');
      options(sel,[['cer','CER 큰 순'],['first_s','첫 표시 지연 큰 순'],['max_growth_gap_s','갱신 공백 큰 순']],'입력 순서');
      controls.append(tag('h4','원음별 측정'),sel);section.append(controls);
      const output=tag('ul',null,'case-list');section.append(output);
      const update=()=>{
        const key=sel.value;
        const selected=key?[...cases].sort((a,b)=>(b[key]??-1)-(a[key]??-1)):cases;
        output.replaceChildren(...selected.map(c=>{
          const rowEl=tag('li');rowEl.append(tag('strong',c.id),
            tag('span',`CER ${c.cer==null?'—':number(c.cer*100)+'%'} · 첫 표시 ${number(c.first_s,3)}초 · 갱신 공백 ${number(c.max_growth_gap_s,3)}초`),
            action('원음 듣기',()=>{panel('listener');listener.open(row.id,null,c.id);}));
          if(c.edits?.operations.length){
            const diff=tag('details',null,'edit-diff');
            diff.append(tag('summary','문자 단위 오류'));
            for(const [index,label] of ['정답','확정'].entries()){
              const text=index?c.edits.hypothesis:c.edits.reference;
              const changes=new Map(c.edits.operations.filter(([op])=>index?op!=='D':op!=='I')
                .map(tuple=>[tuple[index+1],tuple[0]]));
              const line=tag('p');line.append(tag('strong',label+' '));
              [...text].forEach((letter,at)=>{
                const op=changes.get(at);
                if(!op){line.append(letter);return;}
                const mark=tag('mark',letter,`edit-${op}`);
                mark.title={S:'치환',D:'삭제',I:'삽입'}[op];
                mark.setAttribute('aria-label',`${mark.title} ${letter}`);
                line.append(mark);
              });
              diff.append(line);
            }
            rowEl.append(diff);
          }
          return rowEl;
        }));
      };
      sel.onchange=update;update();
    } else if(detail.source_scope) section.append(tag('p',detail.source_scope,'help'));
  }
  async function detailFor(row,section){
    try{return await detail(row.id);}catch(error){section.append(tag('p',error.message,'help'));return null;}
  }
  function chart(host,label,runSeries,xUnit='초'){
    const available=runSeries.filter(row=>row.values.length);
    if(!available.length)return;
    const figure=tag('figure',null,'studio-chart');
    figure.append(tag('figcaption',label));
    const canvas=tag('canvas');canvas.width=768;canvas.height=192;
    canvas.setAttribute('aria-label',label);canvas.setAttribute('role','img');figure.append(canvas);
    const ctx=canvas.getContext('2d'),colors=['#21645b','#405267','#8e653f'];
    const values=available.flatMap(x=>x.values);
    const maxX=xUnit==='%'?100:Math.max(...values.map(r=>r[0]),1),rawLo=Math.min(...values.map(r=>r[1])),
      rawHi=Math.max(...values.map(r=>r[1])),span=Math.max(rawHi-rawLo,1),lo=rawLo-span*.08,hi=rawHi+span*.08;
    const X=x=>52+x/maxX*694,Y=y=>12+(hi-y)/Math.max(hi-lo,1)*148;
    ctx.font='12px monospace';ctx.strokeStyle='#dce2e4';ctx.fillStyle='#5d6a70';
    for(let i=0;i<4;i++){
      const v=hi-i*(hi-lo)/3;
      ctx.beginPath();ctx.moveTo(52,Y(v));ctx.lineTo(746,Y(v));ctx.stroke();
      ctx.fillText(number(v,1),3,Y(v)+4);
    }
    ctx.fillText(`0${xUnit}`,52,184);ctx.fillText(`${number(maxX,0)}${xUnit}`,690,184);
    const legend=tag('div',null,'chart-legend');
    available.forEach((series,index)=>{
      ctx.strokeStyle=colors[index];ctx.lineWidth=2;
      ctx.beginPath();series.values.forEach((val,i)=>i?ctx.lineTo(X(val[0]),Y(val[1])):ctx.moveTo(X(val[0]),Y(val[1])));ctx.stroke();
      if(series.values.length===1){const [x,y]=series.values[0];ctx.fillStyle=colors[index];ctx.fillRect(X(x)-2,Y(y)-2,4,4);}
      const entry=tag('span',series.name);entry.style.setProperty('--series-color',colors[index]);legend.append(entry);
    });
    figure.append(legend);host.append(figure);
  }
  async function compareRuns(event){
    event.preventDefault();
    const keys=['compareBase','compareFirst','compareSecond'].map(id=>$(id).value).filter(Boolean);
    const warn=$('compareWarnings');
    if(new Set(keys).size!==keys.length){warn.textContent='서로 다른 실행을 선택하세요.';return;}
    const selected=keys.map(key=>byId.get(key));
    try{
      const query=new URLSearchParams(keys.map(id=>['id',id]));
      const [comparisons, details]=await Promise.all([api('/api/compare?'+query),Promise.all(keys.map(detail))]);
      report={runs:selected.map(({id,title,conditions,metrics})=>({id,title,conditions,metrics})),comparisons};
      const warnings=comparisons.flatMap(pair=>pair.warnings.map(k=>CONDITION_NAMES[k]||k));
      const limits=[...new Set(comparisons.flatMap(pair=>Object.values(pair.metric_limits)))];
      warn.textContent=warnings.length?`비교 제한 · ${[...new Set(warnings)].join(', ')}이 다르거나 확인되지 않습니다. 변화량은 표시하지 않습니다.`:
        limits.length?`일부 변화량 생략 · ${limits.map(name=>({scope:'측정 범위',samples:'표본',clock:'실제 클럭'})[name]).join(', ')} 확인 필요`:
        '동일 입력과 측정 조건을 확인했습니다.';
      warn.dataset.state=warnings.length||limits.length?'warning':'';
      const head=tag('tr');cell(head,'지표',true);
      selected.forEach((row,i)=>cell(head,`${i===0?'기준 · ':''}${title(row)}`,true));
      $('compareColumns').replaceChildren(head);
      $('compareMetrics').replaceChildren(...METRICS.map(([key,name,unit,digits,mult=1])=>{
        const tr=tag('tr');cell(tr,name);
        selected.forEach((row,index)=>{
          const point=row.metrics[key],td=tag('td');
          td.textContent=point?.value==null?'—':`${number(point.value*mult,digits)} ${unit}`;
          if(point?.scope)td.title=`${point.scope}${point.n==null?'':` · n=${point.n}`}`;
          const delta=comparisons[index-1]?.deltas[key];
          if(delta){
            const text=`${delta.delta>0?'+':''}${number(delta.delta*mult,digits)} ${unit==='%'?'%p':unit}`;
            td.append(tag('small',delta.relative_change==null?text:`${text} · ${number(delta.relative_change*100,1)}%`));
          }
          tr.append(td);
        });
        return tr;
      }));
      $('compareResults').hidden=false;
      $('compareListen').disabled=selected.some(row=>!listenable(row))||
        comparisons[0].warnings.some(key=>['pcm','sources','pacing','gap_s'].includes(key));
      $('compareListen').onclick=()=>{panel('listener');listener.open(keys[0],keys[1]);};
      const charts=$('compareCharts');charts.replaceChildren();
      for(const [name,field,col] of [['CPU 온도 (°C)','thermal',1],['ARM 실클럭 (MHz)','thermal',2],['RSS (MiB)','rss',1]]){
        chart(charts,name,details.map((row,i)=>({name:title(selected[i]),
          values:(row[field]||[]).filter(p=>Number.isFinite(p[col])).map(p=>[p[0],p[col]])})));
      }
      chart(charts,'CPU 관측 시계열 (4코어 %)',details.map((row,i)=>({
        name:[title(selected[i]),row.cpu_scope].filter(Boolean).join(' · '),values:row.cpu||[],
      })));
      chart(charts,'구간별 Decode p95 (ms · 5분 구간 시작)',details.map((row,i)=>({
        name:title(selected[i]),values:Object.entries(row.decode_windows||{})
          .filter(([,point])=>Number.isFinite(point.p95)).map(([time,point])=>[Number(time),point.p95*1000]),
      })));
      for(const [label,key] of [['첫 본문','first'],['단어 끝→표시','word'],['원음 끝→확정','final']]){
        chart(charts,`${label} 누적 분포 (초 · 실행별 표본)`,details.map((row,i)=>({
          name:`${title(selected[i])} · n=${row[`${key}_percentiles`]?.n??0}`,
          values:row[`${key}_distribution`]||[],
        })),'%');
      }
    }catch(error){showError(error);}
  }
  for(const button of document.querySelectorAll('[data-panel],[data-open-panel]'))
    button.onclick=()=>panel(button.dataset.panel||button.dataset.openPanel);
  for(const id of ['runSearch','stageFilter','statusFilter','datasetFilter'])$(id).addEventListener('input',rows);
  $('cerSort').onclick=()=>{cerOrder=cerOrder===1?-1:1;rows();};
  $('compareDataset').onchange=()=>{
    comparisonOptions();$('compareResults').hidden=true;$('compareWarnings').textContent='';
  };
  $('compareForm').onsubmit=compareRuns;
  $('exportComparison').onclick=()=>{
    if(!report)return;
    const url=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:'application/json'}));
    const a=tag('a');a.href=url;a.download='edge-asr-comparison.json';a.click();browser.setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  async function start(){await (panel(location.hash.slice(1))??refresh().catch(showError));}
  return {start};
}
