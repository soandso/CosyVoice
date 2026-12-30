const $ = id => document.getElementById(id);
const say = (message, bad = false) => { $('status').textContent = message; $('status').classList.toggle('bad', bad); };
const showSpeed = () => { $('speed-value').textContent = Number($('speed').value).toFixed(1); };

// server.json holds the address of the server that this copy was downloaded from
fetch('server.json').then(r => r.json()).then(({ server }) => chrome.storage.local.get({ server, token: '', speed: 1 })).then(saved => {
  for (const key of ['server', 'token', 'speed']) $(key).value = saved[key];
  showSpeed();
});
$('speed').addEventListener('input', showSpeed);

function serverOrigin(value) {
  const text = value.trim();
  const url = new URL(/^[a-z]+:\/\//i.test(text) ? text : 'http://' + text);
  if (!['http:', 'https:'].includes(url.protocol)) throw new Error();
  return url;
}

$('form').addEventListener('submit', async event => {
  event.preventDefault();
  let url;
  try {
    url = serverOrigin($('server').value);
  } catch {
    return say('That is not a valid address.', true);
  }
  // Ask for this one host only. This must be the first await, Chrome requires the click to be fresh.
  if (!await chrome.permissions.request({ origins: [url.protocol + '//' + url.hostname + '/*'] })) {
    return say('Chrome needs your permission to reach that address.', true);
  }
  const settings = { server: url.origin, token: $('token').value.trim(), speed: Number($('speed').value) };
  await chrome.storage.local.set(settings);
  $('server').value = settings.server;
  $('save').disabled = true;
  say('Saved. Making a test clip…');
  try {
    const response = await requestSpeech(settings, '你好，廣東話朗讀已經準備好。');
    const audio = new Audio(URL.createObjectURL(await response.blob()));
    await audio.play();
    say('Saved. You should hear a test clip.');
  } catch (error) {
    say('Saved, but the test failed: ' + error.message + '.', true);
  } finally {
    $('save').disabled = false;
  }
});
