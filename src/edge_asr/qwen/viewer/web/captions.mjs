// 저장 기록과 라이브 모두 같은 revision 규칙으로 미확정 자막을 교체한다.
const readable = text => /[\p{L}\p{N}]/u.test(text || '');
export const isCaptionEvent = e => e.displayed || e.type === 'segment_end' ||
  (e.type === 'result' && e.kind === 'partial' && e.status === 'success' &&
   typeof e.hypothesis === 'string' && !e.hypothesis.trim());
const isFinal = e => e.type === 'result' && e.kind === 'final';

export function captionPresentation(events, at, enabled) {
  const key = e => `${e.segment_id}:${e.job_id}:${e.revision??e.job_id}`;
  const updates = new Map();
  const raw = [];
  for (const event of events) {
    if (event.type !== 'caption_display') raw.push(event);
    else if (enabled && event.published_s <= at) updates.set(key(event), event);
  }
  return updates.size ? raw.map(event => {
    if (!isFinal(event) || event.status !== 'success') return event;
    const update = updates.get(key(event));
    if (!update || update.published_s < event.published_s ||
        update.raw_published_s !== event.published_s) return event;
    return {...event, hypothesis:update.hypothesis, display_published_s:update.published_s};
  }) : raw;
}

export function finalRecords(events, at=Infinity) {
  const done=new Map();
  for(const e of events){
    if(!isFinal(e)||e.stale_revision||e.status==='cancelled'||e.published_s>at)continue;
    const old=done.get(e.segment_id);
    if(!old||(e.revision??e.job_id)>(old.revision??old.job_id))done.set(e.segment_id,e);
  }
  return [...done.values()].sort((a,b)=>a.start_frame-b.start_frame||a.segment_id-b.segment_id);
}

export function continuousCaption(events, deferProvisionalPunctuation=false, latestOnly=false, sequential=false) {
  const segments=new Map();
  let change,currentSegment=-1;
  for(const e of events){
    if(!isCaptionEvent(e)||e.stale_revision||e.status==='cancelled')continue;
    const old=segments.get(e.segment_id);
    if(old&&(isFinal(old)||old.type==='segment_end'))continue;
    if(old&&((e.revision??e.job_id)<(old.revision??old.job_id)||(e.job_id===old.job_id&&e.type==='token'&&(old.type==='result'||e.token_index<=old.token_index))))continue;
    if(e.displayed&&!isFinal(e)&&(!['success','provisional'].includes(e.status)||!readable(e.hypothesis)))continue;
    if(sequential&&e.segment_id<currentSegment)continue;
    currentSegment=e.segment_id;
    segments.set(e.segment_id,e);
    change=e;
  }
  // 기존 Transducer 기록에 빈 종료가 없으면 다음 구간에서 이전 부분을 닫는다.
  const rows=[...segments.values()].filter(e=>e.displayed&&(!sequential||isFinal(e)||e.segment_id===currentSegment)).sort((a,b)=>a.segment_id-b.segment_id);
  // 구두점뿐인 확정이 앞서 읽을 수 있던 두 구간 중 하나를 밀어내지 않게 한다.
  const done=rows.filter(e=>isFinal(e)&&(readable(e.hypothesis)||e.status==='failed'));
  const pending=rows.filter(e=>!isFinal(e));
  const visible=latestOnly?[(pending.at(-1)||done.at(-1))].filter(Boolean):[...done.slice(-2),...pending].sort((a,b)=>a.segment_id-b.segment_id);
  const text=visible.map(e=>{
    if(e.status==='failed')return '[전사 실패]';
    const raw=e.hypothesis||'';
    // 이미 뒤 본문이 나온 부호와 확정 원문은 그대로 표시한다.
    return deferProvisionalPunctuation&&!isFinal(e)?raw.replace(/[.!?。？！…]+(?=[”’"'»）)\]}]*\s*$)/u,''):raw;
  }).filter(Boolean).join(' ');
  return {text,last:rows.at(-1),change};
}
