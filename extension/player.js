let current = null;

const tell = (state, message) => chrome.runtime.sendMessage({ target: 'background', state, message }).catch(() => {});

function stop() {
  if (!current) return;
  current.abort.abort();
  current.audio.pause();
  current = null;
}

function play(audio, blob, signal) {
  const url = URL.createObjectURL(blob);
  return new Promise((resolve, reject) => {
    audio.onended = resolve;
    audio.onerror = () => reject(new Error('the speech could not be played'));
    signal.addEventListener('abort', resolve, { once: true });
    audio.src = url;
    audio.play().catch(reject);
  }).finally(() => URL.revokeObjectURL(url));
}

async function speak(settings) {
  stop();
  const job = current = { abort: new AbortController(), audio: new Audio() };
  const { signal } = job.abort;
  const chunks = splitText(settings.text);
  // Make the next piece while the current one plays.
  const request = i => {
    const promise = i < chunks.length ? requestSpeech(settings, chunks[i], signal) : null;
    promise?.catch(() => {});
    return promise;
  };
  try {
    let next = request(0);
    for (let i = 0; i < chunks.length; i++) {
      tell('working', 'making speech');
      const blob = await next;
      if (signal.aborted) return;
      next = request(i + 1);
      tell('playing', 'click to stop');
      await play(job.audio, blob, signal);
      if (signal.aborted) return;
    }
    tell('idle');
  } catch (error) {
    if (signal.aborted) return;
    job.abort.abort();
    tell('error', error.message);
  } finally {
    if (current === job) current = null;
  }
}

chrome.runtime.onMessage.addListener((message, sender) => {
  if (sender.id !== chrome.runtime.id || message.target !== 'player') return;
  if (message.type === 'speak') speak(message);
  if (message.type === 'stop') stop();
});
