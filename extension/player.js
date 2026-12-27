const AHEAD = 2;  // pieces to make beyond the one that plays
const RATE = 16000;
let job = null;
let overlay = null;  // connection to the page that shows the controls

const tell = (state, message) => chrome.runtime.sendMessage({ target: 'background', state, message }).catch(() => {});
const newId = () => crypto.randomUUID();

/** Tell the page and the icon what is going on. */
function update() {
  if (!job) return;
  const { state, index, message, load } = job;
  overlay?.postMessage({ type: 'state', state, index, message, load, ready: job.pieces.map(piece => !!piece.url), time: job.audio.currentTime, starts: job.pieces[index].starts });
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
  job.audio.pause();
  for (const piece of job.pieces) if (piece.url) URL.revokeObjectURL(piece.url);
  job = null;
}

function closeOverlay() {
  overlay?.postMessage({ type: 'close' });
  overlay = null;
}

async function findStarts(words, blob) {
  try {
    const sound = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await blob.arrayBuffer());
    return timeWords(words, sound.getChannelData(0), RATE);
  } catch {
    return null;  // the speech can still play, without following the words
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
  try {
    const blob = await requestSpeech(work.settings, piece.text, signal, id);
    piece.starts = await findStarts(piece.words, blob);
    if (!signal.aborted) piece.url = URL.createObjectURL(blob);
  } finally {
    clearInterval(timer);
    work.load = null;
  }
}

/** Make the piece that is wanted now and the next few, one at a time. */
async function fill() {
  const work = job;
  if (work.filling) return;
  work.filling = true;
  try {
    for (;;) {
      const piece = work.pieces.slice(work.index, work.index + 1 + AHEAD).find(({ url }) => !url);
      if (!piece) break;
      await makePiece(work, piece);
      if (work !== job) return;
      if (work.state === 'loading' && work.pieces[work.index].url) start();
      else update();
    }
  } catch (error) {
    // a piece that is not needed yet is tried again when its turn comes
    if (work === job && work.state === 'loading') setState('error', error.message);
  } finally {
    work.filling = false;
  }
}

/** Play the current piece, from the given word on. */
function start() {
  const { audio, index, pieces, word } = job, { url, starts } = pieces[index];
  audio.src = url;
  audio.currentTime = starts?.[word] || 0;
  job.word = 0;
  resume();
}

function resume() {
  const work = job;
  setState('playing');
  work.audio.play().catch(error => {
    // pausing or changing the piece interrupts play(), that is no failure
    if (work === job && error.name !== 'AbortError') setState('error', 'the speech could not be played');
  });
}

function go(index, word = 0) {
  Object.assign(job, { index, word });
  if (job.pieces[index].url) start();
  else {
    job.audio.pause();
    setState('loading');
  }
  fill();
}

function speak(settings) {
  stop();
  // no controls on this page, so the ones on another page must not stay either
  if (!settings.overlay) closeOverlay();
  const pieces = splitText(settings.text).map(text => ({ text, words: splitWords(text), url: null, starts: null }));
  job = { settings, pieces, index: 0, word: 0, state: 'loading', message: '', load: null, filling: false, badge: '', abort: new AbortController(), audio: new Audio() };
  const work = job;
  work.audio.onended = () => {
    if (work !== job) return;
    if (work.index + 1 < work.pieces.length) go(work.index + 1);
    else setState('done');
  };
  work.audio.ontimeupdate = () => { if (work === job && work.state === 'playing') update(); };
  overlay?.postMessage({ type: 'text', pieces: pieces.map(({ words }) => words) });
  go(0);
}

const controls = {
  toggle() {
    if (job.state === 'playing') {
      job.audio.pause();
      setState('paused');
    } else if (job.state === 'paused') resume();
    else if (job.state === 'done') go(0);
    else if (job.state === 'error') go(job.index);
  },
  back() {
    // like a music player: first to the start of this sentence, then to the one before
    const restart = job.state !== 'loading' && job.audio.currentTime > 1.5;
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
