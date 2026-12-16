// Studio와 같은 원본·Kiwi 표시, revision, 빈 부분 철회 규칙을 파일로 내보낸다.
import {readFileSync} from 'node:fs';
import {captionPresentation, continuousCaption} from '../src/edge_asr/viewer/web/captions.mjs';

const {events, policy, native, defer} = JSON.parse(readFileSync(0, 'utf8'));
const times = [...new Set(events.map(event => event.published_s))].sort((a, b) => a - b);
const states = [];
for (const at of times) {
  const visible = captionPresentation(events, at, policy).filter(event => event.published_s <= at);
  const {text, last, change} = continuousCaption(visible, defer, native, native);
  const previous = states.at(-1);
  let phase = '대기';
  if (change && !change.displayed && previous?.text !== text) phase = '철회';
  else if (last) phase = last.type === 'result' && last.kind === 'final' ? '확정' : '부분';
  if (previous?.text === text && (previous.phase === phase || previous.phase === '철회')) continue;
  if (!change && !last) continue;
  states.push({at, text, phase, segment: change?.segment_id, job: change?.job_id});
}
process.stdout.write(JSON.stringify(states));
