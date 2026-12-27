const DEFAULT_TITLE = 'Speak Cantonese';
const HAS_CHINESE = /\p{Script=Han}/u;
let opening = null;

// Chrome's permission patterns leave out the port.
function hostPattern(server) {
  const { protocol, hostname } = new URL(server);
  return protocol + '//' + hostname + '/*';
}

chrome.runtime.onInstalled.addListener(({ reason }) => {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({ id: 'speak', title: 'Speak "%s" in Cantonese', contexts: ['selection'] });
    chrome.contextMenus.create({ id: 'stop', title: 'Stop speaking', contexts: ['action'] });
  });
  if (reason === 'install') chrome.runtime.openOptionsPage();
});

function show(state, message) {
  const badge = { working: '…', playing: '▶', paused: 'Ⅱ', error: '!' }[state] || '';
  chrome.action.setBadgeBackgroundColor({ color: state === 'error' ? '#a32a1c' : '#0b6b50' });
  chrome.action.setBadgeTextColor({ color: '#ffffff' });
  chrome.action.setBadgeText({ text: badge });
  chrome.action.setTitle({ title: message ? DEFAULT_TITLE + ': ' + message : DEFAULT_TITLE });
}

async function openPlayer() {
  if (await chrome.offscreen.hasDocument()) return;
  // Chrome closes a player that is silent for 30s, and a slow server can take longer. BLOBS has no such limit.
  opening ||= chrome.offscreen.createDocument({
    url: 'player.html', reasons: ['AUDIO_PLAYBACK', 'BLOBS'], justification: 'Fetch and play speech for the selected text'
  }).finally(() => { opening = null; });
  await opening;
}

/** Show the player on the page. Chrome does not allow this on its own pages, there the icon has to do. */
async function openOverlay(tab) {
  if (!tab || tab.id < 0) return false;
  return chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ['overlay.js'] }).then(() => true, () => false);
}

async function speak(text, tab) {
  if (!HAS_CHINESE.test(text)) return show('error', 'the selection has no Chinese text');
  const { server, token = '', speed = 1 } = await chrome.storage.local.get(['server', 'token', 'speed']);
  if (!server || !await chrome.permissions.contains({ origins: [hostPattern(server)] })) {
    show('error', 'set your server first');
    return chrome.runtime.openOptionsPage();
  }
  show('working', 'making speech');
  await openPlayer();
  const overlay = await openOverlay(tab);
  await chrome.runtime.sendMessage({ target: 'player', type: 'speak', text, server, token, speed, overlay });
}

async function stop() {
  if (await chrome.offscreen.hasDocument()) await chrome.runtime.sendMessage({ target: 'player', type: 'stop' });
  show('idle');
}

const report = error => show('error', error.message);

chrome.contextMenus.onClicked.addListener((info, tab) => {
  (info.menuItemId === 'stop' ? stop() : speak(info.selectionText || '', tab)).catch(report);
});

// Clicking the icon stops speech, or opens the settings when nothing is playing.
chrome.action.onClicked.addListener(async () => {
  const badge = await chrome.action.getBadgeText({});
  if (['…', '▶', 'Ⅱ'].includes(badge)) return stop().catch(report);
  show('idle');
  chrome.runtime.openOptionsPage();
});

chrome.runtime.onMessage.addListener((message, sender) => {
  if (sender.id === chrome.runtime.id && message.target === 'background') show(message.state, message.message);
});
