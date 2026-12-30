// Plays speech that may still be arriving.
const RATE = 24000;  // samples per second, as the server sends them
const LEAD = 0.1;  // seconds to get ready before sound that comes late
// Seconds to hold back a long sentence that is still being made. It hides delays later on, which added up to 0.75 s on an A380.
const HOLD = 0.8;

/** The sound of one piece of text, which can grow. */
class Clip {
  buffer = new Float32Array(RATE * 4);
  length = 0;
  odd = new Uint8Array(0);
  done = false;
  problem = '';

  samples(from = 0) { return this.buffer.subarray(from, this.length); }

  addSamples(samples) {
    const length = this.length + samples.length;
    if (length > this.buffer.length) {
      const larger = new Float32Array(length * 2);
      larger.set(this.samples());
      this.buffer = larger;
    }
    this.buffer.set(samples, this.length);
    this.length = length;
  }

  /** Add raw 16 bit samples. The network can cut them anywhere, also in the middle of a sample. */
  addBytes(bytes) {
    const all = new Uint8Array(this.odd.length + bytes.length), count = all.length >> 1;
    all.set(this.odd);
    all.set(bytes, this.odd.length);
    this.odd = all.slice(count * 2);
    const view = new DataView(all.buffer);
    this.addSamples(Float32Array.from({ length: count }, (_, i) => view.getInt16(i * 2, true) / 32768));
  }
}

async function decode(data) {
  const sound = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(data).catch(() => { throw new Error('the speech could not be played'); });
  return sound.getChannelData(0);
}

/** Plays one clip at a time. Calls onEnd when it was heard, with the problem if the clip broke off. */
class Voice {
  context = null;
  clip = null;
  parts = [];  // what was handed to the sound card: { source, at, from, to }, in seconds
  lead = LEAD;
  sent = 0;  // samples of the clip handed over so far

  constructor(onEnd) { this.onEnd = onEnd; }

  play(clip, from, long = false) {
    this.halt();
    this.lead = long && !clip.done ? HOLD : LEAD;
    this.context ||= new AudioContext({ sampleRate: RATE });
    this.clip = clip;
    this.sent = Math.min(Math.round(from * RATE), clip.length);
    this.more();
  }

  /** Hand over sound that has arrived since the last time. */
  more() {
    if (!this.clip || this.sent >= this.clip.length) return;
    const samples = this.clip.samples(this.sent), from = this.sent / RATE;
    const buffer = this.context.createBuffer(1, samples.length, RATE), source = this.context.createBufferSource();
    buffer.copyToChannel(samples, 0);
    source.buffer = buffer;
    source.connect(this.context.destination);
    // right after the part before, or a moment from now when it came too late
    const last = this.parts.at(-1), end = last ? last.at + last.to - last.from : 0, now = this.context.currentTime;
    const at = end > now ? end : Math.ceil((now + (last ? LEAD : this.lead)) * RATE) / RATE;
    source.start(at);
    source.onended = () => this.check();
    this.parts.push({ source, at, from, to: from + buffer.duration });
    this.sent = this.clip.length;
  }

  /** Where the clip is (before its start while it is held back), up to where it can go on, and whether it waits for more sound. */
  position() {
    if (!this.clip) return { time: 0, until: 0, waiting: false };
    const now = this.context.currentTime, until = this.sent / RATE;
    const part = this.parts.findLast(({ at }) => at <= now) || this.parts[0];
    const time = part ? Math.min(part.from + now - part.at, part.to) : until;
    return { time, until, waiting: !this.clip.done && time >= until };
  }

  check() {
    const { clip } = this;
    if (!clip || !(clip.done || clip.problem) || this.sent < clip.length || this.position().time < this.sent / RATE - 0.001) return;
    this.clip = null;
    this.onEnd(clip.problem);
  }

  pause() { this.context?.suspend(); }

  async resume() {
    // Chrome leaves this waiting for ever when it does not allow sound
    await Promise.race([this.context.resume(), new Promise((_, reject) => setTimeout(reject, 3000))]);
  }

  /** Stop and forget the clip. */
  halt() {
    for (const { source } of this.parts) {
      source.onended = null;
      source.stop();
    }
    this.parts = [];
    this.clip = null;
    this.pause();
  }
}
