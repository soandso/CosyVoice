// Shared by the player and the settings page.
const MAX_CHUNK = 80;

/** Cut a sentence that is too long, after a comma where there is one. */
function cutLong(sentence) {
  const parts = [];
  while (sentence.length > MAX_CHUNK) {
    const comma = Math.max(...[...'，、,：:'].map(mark => sentence.lastIndexOf(mark, MAX_CHUNK - 1)));
    let end = comma > 0 ? comma + 1 : MAX_CHUNK;
    // do not cut a character that takes two code units in half
    if (/[\uD800-\uDBFF]/.test(sentence[end - 1])) end -= 1;
    parts.push(sentence.slice(0, end));
    sentence = sentence.slice(end);
  }
  return [...parts, sentence];
}

/** Split text into pieces of whole sentences, so the first can play while the next is made. */
function splitText(text) {
  const chunks = [];
  // a line break ends a sentence, or a title would run into the text below it
  for (const line of text.split(/[\r\n]+/)) {
    const sentences = line.replace(/\s+/g, ' ').match(/[^。！？!?；;]+[。！？!?；;]*[」』”’）)]*/gu) || [];
    let current = '';
    for (const part of sentences.flatMap(cutLong)) {
      // very short sentences sound better together
      const join = current.length < 10 || part.trim().length < 5;
      if (current && (!join || current.length + part.length > MAX_CHUNK)) {
        chunks.push(current);
        current = '';
      }
      current += part;
    }
    chunks.push(current);
  }
  return chunks.map(chunk => chunk.trim()).filter(chunk => /[\p{L}\p{N}]/u.test(chunk));
}

const authorization = token => token ? { Authorization: 'Bearer ' + token } : {};

/** Return how far the server is with a request, or null if it does not say. */
async function requestProgress({ server, token }, id, signal) {
  try {
    const response = await fetch(server + '/progress/' + id, { headers: authorization(token), signal });
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

/** Ask for speech and return the answer once it begins. A server that cannot stream sends an MP3 instead. */
async function requestSpeech({ server, token, speed }, text, { signal, id, stream = false } = {}) {
  const headers = { 'Content-Type': 'application/json', ...authorization(token) };
  let response;
  try {
    response = await fetch(server + '/tts', { method: 'POST', headers, body: JSON.stringify({ id, text, speed, format: 'mp3', stream }), signal });
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new Error('the speech server is not answering');
  }
  if (response.status === 401) throw new Error('the access token is missing or wrong');
  if (!response.ok) throw new Error((await response.text()).slice(0, 200));
  return response;
}
