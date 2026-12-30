// Runs on the page where speech was asked for. The sound itself plays in player.js, so the page's rules cannot block it.
(() => {
  const STYLE = `
    :host { color-scheme: light dark; --card: #fff; --ink: #1f2421; --soft: #5d655f; --line: #d5d6cf; --accent: #0b6b50; --on-accent: #fff; --bad: #a32a1c; }
    @media (prefers-color-scheme: dark) {
      :host { --card: #1f2522; --ink: #ecefeb; --soft: #a3ada6; --line: #39423d; --accent: #63c9a5; --on-accent: #10201a; --bad: #ff9a8a; }
    }
    * { box-sizing: border-box; }
    section { background: var(--card); color: var(--ink); border: 1px solid var(--line); border-radius: 14px; box-shadow: 0 8px 32px rgb(0 0 0 / .28); font: 14px/1.4 system-ui, sans-serif; overflow: hidden; }
    #bar { height: 4px; background: var(--line); }
    #fill { height: 100%; width: 0; background: var(--accent); transition: width .3s; }
    #text { max-height: 8.4rem; overflow-y: auto; overscroll-behavior: contain; padding: .75rem 1rem .25rem; font-size: 1.375rem; line-height: 1.6; overflow-wrap: anywhere; position: relative; }
    .piece { margin-inline-end: .2em; }
    .word { cursor: pointer; border-radius: 4px; color: var(--soft); }
    .word:hover { text-decoration: underline; text-underline-offset: .2em; }
    .heard { color: var(--ink); }
    .now { background: var(--accent); color: var(--on-accent); }
    #row { display: flex; align-items: center; gap: .25rem; padding: .25rem .5rem .5rem 1rem; }
    #status { flex: 1; min-width: 0; color: var(--soft); font-variant-numeric: tabular-nums; }
    #status.bad { color: var(--bad); }
    button { display: grid; place-items: center; width: 44px; height: 44px; padding: 0; border: 0; border-radius: 50%; background: none; color: inherit; cursor: pointer; }
    button:hover { background: var(--line); }
    button:disabled { opacity: .35; cursor: default; background: none; }
    #toggle { background: var(--accent); color: var(--on-accent); }
    :focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
    svg { width: 22px; height: 22px; fill: currentColor; }
    @media (prefers-reduced-motion: reduce) { #fill { transition: none; } }`;
  const ICONS = {
    play: 'M8 5v14l11-7z', pause: 'M6 5h4v14H6zM14 5h4v14h-4z', replay: 'M12 5V1L7 6l5 5V7a6 6 0 1 1-6 6H4a8 8 0 1 0 8-8z',
    back: 'M6 6h2v12H6zM9.5 12 18 6v12z', next: 'M16 6h2v12h-2zM6 6l8.5 6L6 18z', close: 'M18.3 7.1 16.9 5.7 12 10.6 7.1 5.7 5.7 7.1l4.9 4.9-4.9 4.9 1.4 1.4 4.9-4.9 4.9 4.9 1.4-1.4-4.9-4.9z'
  };

  // a second request on the same page starts afresh
  globalThis.closeSpeakCantonese?.();

  const make = (tag, props = {}, ...children) => {
    const element = Object.assign(document.createElement(tag), props);
    element.append(...children);
    return element;
  };
  const icon = name => {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg'), path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('aria-hidden', 'true');
    path.setAttribute('d', ICONS[name]);
    svg.append(path);
    return svg;
  };
  const button = (id, label, name) => {
    const element = make('button', { id, type: 'button', title: label }, icon(name));
    element.setAttribute('aria-label', label);
    element.addEventListener('click', () => port.postMessage({ type: id }));
    return element;
  };

  const host = document.createElement('div'), root = host.attachShadow({ mode: 'closed' }), sheet = new CSSStyleSheet();
  sheet.replaceSync(STYLE);
  root.adoptedStyleSheets = [sheet];
  // the page's own styles must not reach the box
  const place = { all: 'initial', display: 'block', position: 'fixed', inset: 'auto 0 16px 0', margin: '0 auto', width: 'min(40rem, calc(100vw - 32px))', 'z-index': '2147483647' };
  for (const [name, value] of Object.entries(place)) host.style.setProperty(name, value, 'important');
  // a popover lies above everything else on the page, also above a video in full screen
  host.popover = 'manual';

  const fill = make('div', { id: 'fill' }), bar = make('div', { id: 'bar' }, fill);
  const text = make('div', { id: 'text', lang: 'zh-HK' }), status = make('div', { id: 'status' });
  const back = button('back', 'Previous sentence', 'back'), toggle = button('toggle', 'Pause', 'pause'), next = button('next', 'Next sentence', 'next'), close = button('close', 'Stop and close', 'close');
  const box = make('section', {}, bar, text, make('div', { id: 'row' }, status, back, toggle, next, close));
  box.setAttribute('aria-label', 'Speak Cantonese');
  root.append(box);
  // keys pressed here must not trigger the page's own shortcuts
  for (const type of ['keydown', 'keyup', 'keypress']) host.addEventListener(type, event => event.stopPropagation());

  const port = chrome.runtime.connect({ name: 'overlay' });
  let pieces = [], now = null, received = 0, since = performance.now(), frame = 0, marked = null, letters = 0, latest = { index: -1, word: -1, time: 0 };

  function remove() {
    cancelAnimationFrame(frame);
    clearInterval(timer);
    port.disconnect();
    host.remove();
    delete globalThis.closeSpeakCantonese;
  }

  function showText(words) {
    letters = 0;
    text.replaceChildren();
    pieces = words.map((piece, index) => {
      const spans = piece.map((word, i) => {
        const span = make('span', { className: 'word', textContent: word.text });
        span.addEventListener('click', () => port.postMessage({ type: 'seek', index, word: i }));
        return { span, spoken: word.syllables > 0, at: letters += word.syllables };
      });
      text.append(make('span', { className: 'piece' }, ...spans.map(({ span }) => span)));
      return spans;
    });
  }

  /** Mark the word that is spoken now, everything before it was heard. */
  function mark(index, word, active) {
    const key = [index, word, active].join();
    if (key === marked) return;
    marked = key;
    pieces.forEach((piece, i) => piece.forEach(({ span, spoken }, j) => {
      span.classList.toggle('heard', i < index || (i === index && j <= word));
      span.classList.toggle('now', active && spoken && i === index && j === word);
    }));
    const target = pieces[index]?.[Math.max(word, 0)]?.span;
    if (!target) return;
    // move the text only, scrollIntoView would move the page too
    const top = target.offsetTop, bottom = top + target.offsetHeight;
    if (top < text.scrollTop || bottom > text.scrollTop + text.clientHeight) text.scrollTop = top - text.clientHeight / 3;
  }

  function follow() {
    cancelAnimationFrame(frame);
    if (!now || !['playing', 'paused'].includes(now.state)) return;
    const { index, starts, state } = now;
    // the mark waits when the sound does
    const time = Math.min(now.time + (state === 'playing' ? (performance.now() - received) / 1000 : 0), now.until);
    let word = -1;
    starts?.forEach((start, i) => { if (start <= time + 0.03 && pieces[index][i].spoken) word = i; });
    // word times get better while more sound arrives, that must not move the mark back
    if (index === latest.index && time > latest.time - 0.3) word = Math.max(word, latest.word);
    latest = { index, word, time };
    mark(index, word, true);
    const heard = word >= 0 ? pieces[index][word].at : index ? pieces[index - 1].at(-1).at : 0;
    fill.style.width = 100 * heard / letters + '%';
    if (state === 'playing') frame = requestAnimationFrame(follow);
  }

  function showStatus() {
    if (!now) return void (status.textContent = 'Starting…');
    const { state, index, load, message } = now, count = pieces.length > 1 ? ' · ' + (index + 1) + ' of ' + pieces.length : '';
    status.classList.toggle('bad', state === 'error');
    if (state === 'loading') {
      const mine = load?.piece === index ? load : null, percent = Math.floor((mine?.progress || 0) * 100);
      status.textContent = (mine?.waiting ? 'Waiting for the server…' : 'Making speech…') + (percent ? ' ' + percent + '%' : '') + ' · ' + Math.round((performance.now() - since) / 1000) + 's' + count;
      fill.style.width = Math.max(percent, 2) + '%';
    } else status.textContent = { playing: now.waiting ? 'Making more speech…' : 'Speaking', paused: 'Paused', done: 'Finished', error: 'Error: ' + message }[state] + (state === 'done' || state === 'error' ? '' : count);
  }

  function showState(message) {
    if (message.state === 'loading' && (now?.state !== 'loading' || now.index !== message.index)) since = performance.now();
    now = message;
    received = performance.now();
    const { state, index } = now;
    const [name, label] = { playing: ['pause', 'Pause'], done: ['replay', 'Play again'], error: ['replay', 'Try again'] }[state] || ['play', 'Play'];
    if (toggle.title !== label) {
      toggle.replaceChildren(icon(name));
      toggle.title = label;
      toggle.setAttribute('aria-label', label);
    }
    toggle.disabled = state === 'loading';
    next.disabled = index + 1 >= pieces.length;
    if (state === 'loading') mark(index, -1, false);
    if (state === 'done') {
      mark(pieces.length, -1, false);
      fill.style.width = '100%';
    }
    showStatus();
    follow();
  }

  port.onMessage.addListener(message => {
    if (message.type === 'close') remove();
    if (message.type === 'text') showText(message.pieces);
    if (message.type === 'state') showState(message);
  });
  port.onDisconnect.addListener(remove);
  const timer = setInterval(() => { if (!now || now.state === 'loading') showStatus(); }, 500);
  globalThis.closeSpeakCantonese = remove;

  (document.body || document.documentElement).append(host);
  host.showPopover();
  showStatus();
})();
