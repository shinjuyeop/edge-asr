import {PCM_RATE, PCM_WINDOW} from './pcm-resampler.mjs';

export function microphoneAvailable(browser) {
  return Boolean(browser.isSecureContext && browser.navigator.mediaDevices?.getUserMedia &&
    browser.AudioContext && browser.AudioWorkletNode);
}

export function pcmPacket(frame, captureEnd, pcm) {
  const packet = new Uint8Array(12 + pcm.byteLength);
  const header = new DataView(packet.buffer);
  header.setUint32(0, frame);
  header.setFloat64(4, captureEnd);
  packet.set(new Uint8Array(pcm), 12);
  return packet;
}

export async function openBrowserMic(browser, {device, seconds, start, transmit, finish, observe, failed}) {
  const context = new browser.AudioContext();
  const now = () => browser.performance.now() / 1000;
  const resumed = context.resume();
  resumed.catch(() => {});
  let stream, source, worklet, closed = false, stopping = false;
  let offset, terminal, resolveTerminal, rejectTerminal;
  const pending = new Set();
  const timeout = new AbortController();
  let maxInFlight = 0;
  let deadline;
  function releaseTracks() {
    source?.disconnect();
    source = null;
    for (const track of stream?.getTracks() || []) track.stop();
  }
  function close() {
    if (closed) return;
    closed = true;
    browser.clearTimeout(deadline);
    timeout.abort();
    releaseTracks();
    if (worklet) {
      worklet.port.onmessage = null;
      worklet.port.close();
      worklet.disconnect();
    }
    void context.close().catch(() => {});
    resolveTerminal?.();
  }
  async function fail(error) {
    if (closed) return;
    // Reject the waiting UI action, if any, while still releasing the device immediately.
    rejectTerminal?.(error);
    close();
    await failed(error);
  }
  function stopped() {
    if (closed || stopping) return terminal;
    stopping = true;
    releaseTracks();
    worklet.port.postMessage('flush');
    browser.clearTimeout(deadline);
    deadline = browser.setTimeout(() => void fail(Error('브라우저 마이크를 정상 종료하지 못했습니다.')), 2500);
    return terminal;
  }
  try {
    if (!microphoneAvailable(browser)) throw Error('localhost의 지원 브라우저에서 마이크를 사용하세요.');
    const audio = {channelCount: 1, echoCancellation: false, autoGainControl: false, noiseSuppression: false};
    if (device !== 'default') audio.deviceId = {exact: device};
    stream = await browser.navigator.mediaDevices.getUserMedia({audio});
    await resumed;
    const track = stream.getAudioTracks()[0];
    if (!track || track.readyState !== 'live') throw Error('브라우저 마이크에서 음성 트랙을 얻지 못했습니다.');
    await context.audioWorklet.addModule('/mic-worklet.mjs');
    const format = {context_rate: context.sampleRate, track_rate: track.getSettings().sampleRate ?? null};
    source = context.createMediaStreamSource(stream);
    worklet = new browser.AudioWorkletNode(context, 'edge-microphone', {
      numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
      processorOptions: {limit: seconds * PCM_RATE},
    });
    terminal = new Promise((resolve, reject) => { resolveTerminal = resolve; rejectTerminal = reject; });
    terminal.catch(() => {});
    track.addEventListener('ended', () => void fail(Error('브라우저 마이크 연결이 끊겼습니다.')));
    worklet.onprocessorerror = () => void fail(Error('브라우저 PCM 처리에서 오류가 발생했습니다.'));
    worklet.port.onmessage = ({data}) => {
      if (closed) return;
      if (data.type === 'error') {
        void fail(Error(data.message));
      } else if (data.type === 'pcm') {
        if (pending.size >= PCM_WINDOW) {
          void fail(Error('브라우저 PCM 전송 큐가 가득 찼습니다.'));
          return;
        }
        const sent = now(), captured = data.contextEnd + offset;
        observe({type: 'microphone_produced', frame: data.frame, frames: data.pcm.byteLength / 2,
          captured_s: captured, sent_s: sent});
        const operation = transmit(pcmPacket(data.frame, captured, data.pcm), timeout.signal);
        pending.add(operation);
        maxInFlight = Math.max(maxInFlight, pending.size);
        operation.then(reply => {
          pending.delete(operation);
          if (closed) return;
          if (reply.frame !== data.frame) {
            void fail(Error('RP5가 확인한 프레임 좌표가 일치하지 않습니다.'));
            return;
          }
          observe({type: 'microphone_chunk', frame: data.frame, frames: data.pcm.byteLength / 2,
            captured_s: captured, sent_s: sent, received_rp5_s: reply.received_s,
            ack_s: now(), max_in_flight: maxInFlight});
          worklet.port.postMessage('ack');
        }, error => {
          pending.delete(operation);
          void fail(error);
        });
      } else if (data.type === 'finish') {
        releaseTracks();
        browser.clearTimeout(deadline);
        deadline = browser.setTimeout(() => void fail(Error('RP5 종료 확인이 지연됐습니다.')), 2500);
        void Promise.all(pending).then(async () => {
          if (closed) return;
          if (!data.limit) await finish(data.frame);
          close();
        }).catch(fail);
      }
    };
    await start(format);
    if (closed) throw Error('입력 준비 중 브라우저 마이크 연결이 끊겼습니다.');
    offset = now() - context.currentTime;
    observe({type: 'microphone_format', ...format, context_offset_s: offset});
    worklet.connect(context.destination); // The worklet writes only silence to the output.
    source.connect(worklet);
    worklet.port.postMessage('start');
    return {close, stop: stopped};
  } catch (error) {
    close();
    throw error;
  }
}
