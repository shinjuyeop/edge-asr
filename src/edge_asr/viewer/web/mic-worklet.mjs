import {PCM_CHUNK, PCM_RATE, PCM_WINDOW, PcmResampler, pcm16} from './pcm-resampler.mjs';

class EdgeMicrophone extends AudioWorkletProcessor {
  constructor({processorOptions}) {
    super();
    this.resampler = new PcmResampler(sampleRate);
    this.limit = processorOptions.limit;
    this.outstanding = 0;
    this.frames = 0;
    this.offset = 0;
    this.buffer = new DataView(new ArrayBuffer(PCM_CHUNK * 2));
    this.origin = null;
    this.active = false;
    this.ended = false;
    this.emit = sample => {
      if (this.ended) return;
      this.buffer.setInt16(this.offset * 2, pcm16(sample), true);
      this.offset++;
      if (this.offset === PCM_CHUNK) this.send();
      if (!this.ended && this.frames + this.offset === this.limit) this.finish(false);
    };
    this.port.onmessage = ({data}) => {
      if (data === 'start') this.active = true;
      if (data === 'ack') this.outstanding--;
      if (data === 'flush') this.finish(true);
    };
  }

  send() {
    if (!this.offset || this.ended) return;
    if (this.outstanding >= PCM_WINDOW) {
      this.ended = true;
      this.port.postMessage({type: 'error', message: '브라우저 PCM 전송 대기가 320ms 한도를 넘었습니다.'});
      return;
    }
    const frame = this.frames;
    this.frames += this.offset;
    const pcm = this.buffer.buffer.slice(0, this.offset * 2);
    const contextEnd = this.origin + this.frames / PCM_RATE;
    this.offset = 0;
    this.outstanding++;
    this.port.postMessage({type: 'pcm', frame, contextEnd, pcm}, [pcm]);
  }

  finish(flush) {
    if (this.ended) return;
    if (flush) this.resampler.drain(this.emit, true);
    if (this.ended) return;
    this.send();
    if (this.ended) return;
    this.ended = true;
    this.port.postMessage({type: 'finish', frame: this.frames, limit: this.frames === this.limit});
  }

  process(inputs) {
    if (!this.ended && this.active && inputs[0].length) {
      this.firstFrame ??= currentFrame;
      this.origin ??= this.firstFrame / sampleRate;
      if (currentFrame !== this.firstFrame + this.resampler.input) {
        this.ended = true;
        this.port.postMessage({type:'error', message:'브라우저 오디오 프레임이 연속적이지 않습니다.'});
      } else {
        this.resampler.push(inputs[0], this.emit);
      }
    }
    return true;
  }
}

registerProcessor('edge-microphone', EdgeMicrophone);
