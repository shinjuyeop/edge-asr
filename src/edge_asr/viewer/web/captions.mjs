// 저장 기록과 라이브 모두 같은 revision 규칙으로 미확정 자막을 교체한다.
const readable = text => /[\p{L}\p{N}]/u.test(text || '');
export const isCaptionEvent = e => e.displayed || e.type === 'segment_end' ||
  (e.type === 'result' && e.kind === 'partial' && e.status === 'success' &&
   typeof e.hypothesis === 'string' && !e.hypothesis.trim());
const isFinal = e => e.type === 'result' && e.kind === 'final';

function spacePrefix(before, formatted, text) {
  const old = Array.from(before), current = Array.from(text);
  let common = 0;
  for (let i = 0; i < current.length && old[i] === current[i]; i++) {
    if (!/\s/u.test(current[i])) common++;
  }
  if (!common) return text;
  const cut = value => {
    let count = 0, offset = 0;
    for (const char of value) {
      offset += char.length;
      if (!/\s/u.test(char) && ++count === common) return offset;
    }
    return offset;
  };
  return formatted.slice(0, cut(formatted)) + text.slice(cut(text));
}

export function captionPresentation(events, at, policy) {
  const key = e => `${e.segment_id}:${e.job_id}:${e.revision??e.job_id}`;
  const live = policy === 'live';
  const updates = new Map();
  const raw = [];
  const rawByKey = live ? new Map() : null;
  let active, closedAt = -Infinity;
  for (const event of events) {
    if (event.type !== 'caption_display') {
      raw.push(event);
      if (live && event.published_s <= at && !event.stale_revision &&
          (event.type === 'result' || event.type === 'segment_end')) {
        if (event.type === 'result' && event.status === 'success' && event.hypothesis?.trim()) {
          if (event.kind === 'partial') rawByKey.set(key(event), event);
          active = event;
        } else {
          active = null;
          closedAt = event.published_s;
        }
      }
    }
    else if (policy && policy !== 'raw' && event.published_s <= at &&
             (event.spacing_scope !== 'recent' || live)) updates.set(key(event), event);
  }
  let carried;
  if (active && !updates.has(key(active))) {
    for (const update of updates.values()) {
      const prior = rawByKey.get(key(update));
      if (prior?.segment_id === active.segment_id && update.kind === 'partial' &&
          prior.published_s > closedAt && prior.published_s === update.raw_published_s &&
          update.published_s <= active.published_s &&
          (!carried || update.published_s > carried[1].published_s)) carried = [prior, update];
    }
  }
  return updates.size ? raw.map(event => {
    if (event.type !== 'result' || event.status !== 'success' ||
        (!isFinal(event) && !(live && event.kind === 'partial' && event.hypothesis?.trim()))) return event;
    const update = updates.get(key(event));
    if (!update && event === active && carried) {
      return {...event, hypothesis:spacePrefix(carried[0].hypothesis,carried[1].hypothesis,event.hypothesis)};
    }
    if (!update || update.published_s < event.published_s ||
        (update.kind || 'final') !== event.kind ||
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

export function captionVtt(finals, frames) {
  const timestamp = frame => new Date(Math.round(frame / 16)).toISOString().slice(11, 23);
  const cues = finals.flatMap(row => {
    const start = row.owned_start_frame ?? row.start_frame;
    const end = Math.min(frames, row.end_frame ?? NaN);
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 ||
        Math.round(end / 16) <= Math.round(start / 16)) return [];
    const text = row.hypothesis.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'})[c])
      .replace(/\r?\n/g, ' ');
    return [`${timestamp(start)} --> ${timestamp(end)}\n${text}\n\n`];
  });
  return 'WEBVTT\n\n' + cues.join('');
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
