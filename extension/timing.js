// Works out when each word of a clip is spoken. The server sends sound only, so this is an estimate:
// a Chinese character is one syllable, syllables take about equally long, and punctuation is where the pauses are.
const FRAME = 0.01;  // seconds
const PAUSE = 0.12;  // seconds, a shorter gap can be the closed mouth before a k, p or t

/** Split text into words, each with its number of syllables. Punctuation has none. */
function splitWords(text) {
  return [...new Intl.Segmenter('zh-HK', { granularity: 'word' }).segment(text)].map(({ segment }) => ({ text: segment, syllables: countSyllables(segment) }));
}

function countSyllables(word) {
  let count = 0;
  for (const [part] of word.matchAll(/\p{Script=Han}|[\d,]*\d|\p{Script=Latin}+|[%$＄％]/gu)) {
    if (/\d/.test(part)) {
      // 128 is read as 一百二十八
      const digits = part.replace(/,/g, '');
      const read = 2 * digits.length - 1 - (digits.match(/0/g) || []).length;
      // 18 is 十八, without a 一
      count += digits.length > 4 ? digits.length : Math.max(1, /^1\d$/.test(digits) ? read - 1 : read);
    } else if (/[%％]/.test(part)) count += 3;
    else if (/\p{Script=Latin}/u.test(part)) count += part === part.toUpperCase() ? part.length : (part.match(/[aeiouy]+/gi) || [1]).length;
    else count += 1;
  }
  return count;
}

/** Return the stretches of sound between the pauses, as [start, end] in seconds. */
function findSpeech(samples, rate) {
  const size = Math.round(rate * FRAME), levels = [];
  for (let at = 0; at < samples.length; at += size) {
    let sum = 0;
    for (const sample of samples.subarray(at, at + size)) sum += sample * sample;
    levels.push(Math.sqrt(sum / size));
  }
  const loud = levels.reduce((a, b) => Math.max(a, b), 0) * 0.03, stretches = [];
  levels.forEach((level, i) => {
    if (level <= loud) return;
    const last = stretches.at(-1), start = i * FRAME;
    if (last && start - last[1] < PAUSE) last[1] = start + FRAME;
    else stretches.push([start, start + FRAME]);
  });
  return stretches;
}

const countAll = words => words.reduce((sum, word) => sum + word.syllables, 0);
const soundLength = speech => speech.reduce((sum, [start, end]) => sum + end - start, 0);

/** Return the seconds of sound that one syllable takes in a whole clip, or 0. */
function measurePace(words, samples, rate) {
  return soundLength(findSpeech(samples, rate)) / (countAll(words) || Infinity);
}

/** Return the second at which each word starts. While the clip is still being made, pass how long a syllable usually takes. */
function timeWords(words, samples, rate, usualPace = 0) {
  const speech = findSpeech(samples, rate), total = countAll(words), missing = total * usualPace - soundLength(speech);
  if (missing > 0 && speech.length) {
    // carry on where the sound ends for now
    const made = samples.length / rate, last = speech.at(-1);
    if (made - last[1] < PAUSE) last[1] += missing;
    else speech.push([made, made + missing]);
  }
  const sounding = soundLength(speech);
  if (!total || !sounding) return words.map(() => 0);
  // pauses[i] is how much sound comes before the pause after stretch i
  const pauses = [];
  speech.slice(0, -1).reduce((sum, [start, end]) => (pauses.push(sum + end - start), pauses.at(-1)), 0);
  // tie punctuation to the pause nearest to where it is expected
  const ties = [[0, 0]];
  let before = 0;
  for (const word of words) {
    before += word.syllables;
    if (word.syllables || !/[\p{P}\n]/u.test(word.text) || before === total) continue;
    const [lastSyllables, lastSound] = ties.at(-1);
    if (before === lastSyllables) continue;
    const pace = (sounding - lastSound) / (total - lastSyllables), expected = lastSound + (before - lastSyllables) * pace;
    const near = pauses.filter(at => at > lastSound && Math.abs(at - expected) < Math.max(2 * pace, 0.25 * (expected - lastSound)));
    if (near.length) ties.push([before, near.reduce((a, b) => Math.abs(b - expected) < Math.abs(a - expected) ? b : a)]);
  }
  ties.push([total, sounding]);

  const toClip = sound => {
    for (const [start, end] of speech) {
      // a word that begins right at a pause begins after it
      if (sound < end - start - 1e-6) return start + sound;
      sound -= end - start;
    }
    return speech.at(-1)[1];
  };
  let spoken = 0;
  return words.map(word => {
    const i = Math.max(1, ties.findIndex(([syllables]) => syllables > spoken));
    const [fromSyllables, fromSound] = ties[i - 1], [toSyllables, toSound] = ties[i];
    const sound = spoken >= total ? sounding : fromSound + (spoken - fromSyllables) / (toSyllables - fromSyllables) * (toSound - fromSound);
    spoken += word.syllables;
    return toClip(sound);
  });
}
