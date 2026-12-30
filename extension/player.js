const AHEAD = 2;  // pieces to make beyond the one that plays
let job = null;
let pace = 0.19;  // seconds of sound per syllable at normal speed, learned from every whole piece
let overlay = null;  // connection to the page that shows the controls

const tell = (state, message) => chrome.runtime.sendMessage({ target: 'background', state, message }).catch(() => {});
const newId = () => crypto.randomUUID();

/** Tell the page and the icon what is going on. */
function update() {
  if (!job) return;
  const { state, index, message, load } = job;
  overlay?.postMessage({ type: 'state', state, index, message, load, ...voice.position(), starts: job.pieces[index].starts });
  const badge = { loading: ['working', 'making speech'], playing: ['playing', 'click to stop'], paused: ['paused', 'paused, click to stop'], done: ['idle'], error: ['error', message] }[state];
  // repeating the same badge would keep Chrome busy for nothing
  if (job.badge !== badge.join()) tell(...badge);
  job.badge = badge.join();
}

function setState(state, message = '') {
  Object.assign(job, { state, message });
  update();
}

function stop() {
  if (!job) return;
  job.abort.abort();
  voice.halt();
  job = null;
}

function closeOverlay() {
  overlay?.postMessage({ type: 'close' });
  overlay = null;
}

/** Work out the word times again from what there is of a piece. */
function findStarts({ settings, abort }, piece) {
  if (abort.signal.aborted) return;
  const samples = piece.clip.samples(), usual = pace / settings.speed;
  piece.starts = timeWords(piece.words, samples, RATE, piece.clip.done ? 0 : usual);
  if (piece.clip.done) pace = Math.min(0.4, Math.max(0.1, measurePace(piece.words, samples, RATE) * settings.speed)) || pace;
}

/** Whether there is sound for the word that is wanted. */
const canStart = ({ clip, starts }, word) => clip.length > 0 && (clip.done || (starts[word] || 0) < clip.length / RATE);

function onSound(work, piece) {
  findStarts(work, piece);
  if (work !== job) return;
  if (piece !== work.pieces[work.index]) return;
  if (work.state === 'loading' && canStart(piece, work.word)) start();
  else {
    voice.more();
    update();
  }
}

/** Make one piece, and report how far the server is. */
async function makePiece(work, piece) {
  const id = newId(), { signal } = work.abort;
  let busy = false;
  work.load = { piece: work.pieces.indexOf(piece), progress: 0, waiting: false };
  const timer = setInterval(async () => {
    if (busy) return;
    busy = true;
    const now = await requestProgress(work.settings, id, signal);
    busy = false;
    if (!now || work.load?.id !== id) return;
    const working = now.state === 'working';
    work.load.waiting = !working && !work.load.progress;
    work.load.progress = Math.max(work.load.progress, now.progress);
    if (work === job) update();
  }, 700);
  work.load.id = id;
  const heard = () => {
    clearInterval(timer);
    work.load = null;
  };
  piece.clip = new Clip();
  piece.starts = null;
  try {
    const response = await requestSpeech(work.settings, piece.text, { signal, id, stream: true });
    if (/^audio\/pcm/.test(response.headers.get('Content-Type'))) {
      const reader = response.body.getReader();
      for (let part = await reader.read(); !part.done; part = await reader.read()) {
        heard();
        piece.clip.addBytes(part.value);
        onSound(work, piece);
      }
    } else piece.clip.addSamples(await decode(await response.arrayBuffer()));
    piece.clip.done = true;
    onSound(work, piece);
  } catch (error) {
    if (!piece.clip.length || signal.aborted) throw error;
    throw new Error('the speech broke off');
  } finally {
    heard();
  }
}

/** Make the piece that is wanted now and the next few, one at a time. */
async function fill() {
  const work = job;
  if (work.filling) return;
  work.filling = true;
  let piece;
  try {
    for (;;) {
      piece = work.pieces.slice(work.index, work.index + 1 + AHEAD).find(({ clip }) => !clip.done);
      if (!piece) break;
      await makePiece(work, piece);
      if (work !== job) return;
      update();
    }
  } catch (error) {
    if (work !== job) return;
    // a piece that is not needed yet is tried again when its turn comes, one that already plays is heard to where it broke off
    piece.clip.problem = error.message;
    if (work.state === 'loading') setState('error', error.message);
    else voice.check();
  } finally {
    work.filling = false;
  }
}

/** Play the current piece, from the given word on. */
function start() {
  const { index, pieces, word } = job, { clip, starts, text } = pieces[index];
  voice.play(clip, starts[word] || 0, text.length > 20);
  job.word = 0;
  resume();
}

function resume() {
  const work = job;
  setState('playing');
  voice.resume().catch(() => { if (work === job && work.state === 'playing') setState('error', 'the speech could not be played'); });
}

function go(index, word = 0) {
  Object.assign(job, { index, word });
  const piece = job.pieces[index];
  if (piece.clip.problem) piece.clip = new Clip();
  if (canStart(piece, word)) start();
  else {
    voice.halt();
    setState('loading');
  }
  fill();
}

const voice = new Voice(problem => {
  if (problem) setState('error', problem);
  else if (job.index + 1 < job.pieces.length) go(job.index + 1);
  else {
    voice.pause();
    setState('done');
  }
});

setInterval(() => {
  if (job?.state !== 'playing') return;
  voice.check();
  update();
}, 250);

function speak(settings) {
  stop();
  // no controls on this page, so the ones on another page must not stay either
  if (!settings.overlay) closeOverlay();
  const pieces = splitText(settings.text).map(text => ({ text, words: splitWords(text), clip: new Clip(), starts: null }));
  job = { settings, pieces, index: 0, word: 0, state: 'loading', message: '', load: null, filling: false, badge: '', abort: new AbortController() };
  overlay?.postMessage({ type: 'text', pieces: pieces.map(({ words }) => words) });
  go(0);
}

const controls = {
  toggle() {
    if (job.state === 'playing') {
      voice.pause();
      setState('paused');
    } else if (job.state === 'paused') resume();
    else if (job.state === 'done') go(0);
    else if (job.state === 'error') go(job.index);
  },
  back() {
    // like a music player: first to the start of this sentence, then to the one before
    const restart = job.state !== 'loading' && voice.position().time > 1.5;
    go(restart ? job.index : Math.max(0, job.index - 1));
  },
  next() { if (job.index + 1 < job.pieces.length) go(job.index + 1); },
  seek({ index, word }) { if (job.pieces[index]?.words[word]) go(index, word); },
  close() {
    stop();
    closeOverlay();
    tell('idle');
  }
};

chrome.runtime.onConnect.addListener(port => {
  if (port.sender.id !== chrome.runtime.id || port.name !== 'overlay') return;
  // only the page where speech was asked for last shows the controls
  closeOverlay();
  overlay = port;
  port.onMessage.addListener(message => {
    if (port === overlay && job && Object.hasOwn(controls, message.type)) controls[message.type](message);
  });
  // speech goes on when the page is left, the icon still stops it
  port.onDisconnect.addListener(() => { if (port === overlay) overlay = null; });
});

chrome.runtime.onMessage.addListener((message, sender) => {
  if (sender.id !== chrome.runtime.id || message.target !== 'player') return;
  if (message.type === 'speak') speak(message);
  if (message.type === 'stop') {
    stop();
    closeOverlay();
  }
});
