// A streaming, band-limited conversion on one continuous sample clock.
export const PCM_RATE = 16000;
export const PCM_CHUNK = 1280;
export const PCM_WINDOW = 4;
const HALF = 32;
const PHASES = 256;
const RING = 128;

export class PcmResampler {
  constructor(rate) {
    this.rate = rate;
    this.input = 0;
    this.output = 0;
    this.ring = new Float32Array(RING);
    const cutoff = 0.46 * Math.min(1, PCM_RATE / rate);
    this.filters = rate === PCM_RATE ? null : Array.from({length: PHASES}, (_, phase) => {
      const weights = new Float32Array(2 * HALF);
      let total = 0;
      for (let i = 0; i < weights.length; i++) {
        const x = i - HALF + 1 - phase / PHASES;
        const angle = 2 * Math.PI * cutoff * x;
        const sinc = angle ? Math.sin(angle) / angle : 1;
        weights[i] = sinc * (0.5 + 0.5 * Math.cos(Math.PI * x / HALF));
        total += weights[i];
      }
      return weights.map(weight => weight / total);
    });
  }

  push(channels, emit) {
    for (let i = 0; i < channels[0].length; i++) {
      let mono = 0;
      for (const channel of channels) mono += channel[i];
      mono /= channels.length;
      this.ring[this.input % RING] = mono;
      this.input++;
      if (!this.filters) {
        this.output++;
        emit(mono);
      } else {
        this.drain(emit, false);
      }
    }
  }

  drain(emit, final) {
    if (!this.filters) return;
    const limit = Math.floor(this.input * PCM_RATE / this.rate);
    while (this.output < limit) {
      const position = this.output * this.rate;
      const center = Math.floor(position / PCM_RATE);
      if (!final && center + HALF >= this.input) break;
      const phase = Math.floor((position % PCM_RATE) * PHASES / PCM_RATE);
      const weights = this.filters[phase];
      let sample = 0;
      for (let i = 0; i < weights.length; i++) {
        const frame = center - HALF + 1 + i;
        if (frame >= 0 && frame < this.input) sample += weights[i] * this.ring[frame % RING];
      }
      this.output++;
      emit(sample);
    }
  }
}

export function pcm16(sample) {
  return Math.min(32767, Math.max(-32768, Math.round(sample * 32768)));
}
