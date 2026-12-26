// Shared by the player and the settings page.
const MAX_CHUNK = 80;

/** Split text into pieces of whole sentences, so speech can start before all of it is made. */
function splitText(text) {
  const sentences = text.replace(/\s+/g, ' ').match(/[^。！？!?；;]+[。！？!?；;]*[」』”’）)]*/gu) || [];
  const chunks = [];
  let current = '';
  for (let sentence of sentences) {
    if (current && current.length + sentence.length > MAX_CHUNK) {
      chunks.push(current);
      current = '';
    }
    current += sentence;
  }
  if (current) chunks.push(current);
  return chunks.map(chunk => chunk.trim()).filter(chunk => /[\p{L}\p{N}]/u.test(chunk));
}

async function requestSpeech({ server, token, speed }, text, signal) {
  const headers = { 'Content-Type': 'application/json' };
  if (token) headers.Authorization = 'Bearer ' + token;
  let response;
  try {
    response = await fetch(server + '/tts', { method: 'POST', headers, body: JSON.stringify({ text, speed, format: 'mp3' }), signal });
  } catch (error) {
    if (error.name === 'AbortError') throw error;
    throw new Error('the speech server is not answering');
  }
  if (response.status === 401) throw new Error('the access token is missing or wrong');
  if (!response.ok) throw new Error((await response.text()).slice(0, 200));
  return response.blob();
}
