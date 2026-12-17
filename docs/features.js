/* globals instruments, studioInserts */
(() => {
  'use strict';

  const $ = (selector, root = document) => root.querySelector(selector);
  const all = (selector, root = document) => Array.from(root.querySelectorAll(selector));
  const icon = (button, name) => $('use', button).setAttribute('href', '#' + name);
  const player = $('#player');
  const spectrumTour = $('#spectrum-tour');
  const notice = $('#notice');
  const audition = $('#audition');
  const mutes = all('.mute');
  const instrument = $('#instrument');
  const preset = $('#preset');
  let context;
  let comparisonOutput;
  let source;
  let requested = 0;
  let patch;

  let hideNotice;

  function warn() {
    clearTimeout(hideNotice);
    notice.textContent = 'Audio unavailable. Please try again.';
    notice.hidden = false;
    hideNotice = setTimeout(() => { notice.hidden = true; }, 5000);
  }

  function updateVolume() {
    const silent = player.muted;
    if (comparisonOutput) {
      comparisonOutput.gain.setTargetAtTime(silent ? 0 : .8, context.currentTime, .004);
    }
    for (const mute of mutes) {
      mute.title = (silent ? 'Unmute ' : 'Mute ') + 'previews';
      mute.setAttribute('aria-label', mute.title);
      mute.setAttribute('aria-pressed', String(silent));
      icon(mute, silent ? 'muted' : 'speaker');
    }
  }
  for (const mute of mutes) mute.addEventListener('click', () => {
    player.muted = !player.muted;
    updateVolume();
  });
  updateVolume();

  function showTransport() {
    const sounding = !player.paused && !player.ended;
    icon(audition, sounding ? 'stop' : 'play');
    if (!sounding) audition.style.removeProperty('--played');
    $('span', audition).textContent = sounding ? 'Stop sound' : 'Play sound';
  }

  function stop() {
    requested++;
    player.pause();
    source = null;
    showTransport();
  }

  async function play(item) {
    spectrumTour.pause();
    stopComparison();
    notice.hidden = true;
    const request = ++requested;
    if (source !== item || player.error) {
      player.pause();
      source = item;
      player.src = item.url;
    }
    try {
      await player.play();
    } catch (error) {
      if (request === requested && error.name !== 'AbortError') {
        stop();
        warn();
      }
    }
  }

  for (const event of ['play', 'pause', 'playing', 'ended']) {
    player.addEventListener(event, showTransport);
  }
  player.addEventListener('error', () => {
    if (source && player.error) {
      stop();
      warn();
    }
  });
  player.addEventListener('timeupdate', () => {
    if (source === patch && isFinite(player.duration) && !player.paused) {
      audition.style.setProperty('--played', (100 * player.currentTime / player.duration) + '%');
    }
  });

  // Each patch has its own five-second excerpt and matching editor capture.
  const shot = $('#instruments .shot');
  const previous = $('#previous');
  const next = $('#next-preset');
  const guitarTakes = [
    'Studio electric. Listen for the alternating pick strokes between the chords.',
    'Studio electric with Upstroke. The high strings sound first on each offbeat.',
    'Nylon strings. The bass note rings under the picked melody.',
    'Tight rhythm with Dead note. The fretting hand stops the strings so the pick carries the rhythm.',
    'Studio electric with Harmonic. Let the high overtones ring across the next note.',
    'Arena stack. The same riff runs an octave apart through a driven cabinet.',
    'Singing lead with Slide. Listen for the pitch moving between frets. Change Slide time to stretch the move.',
    'Tight rhythm with Downstroke. Palm mute shortens the chords and leaves space between hits.',
    'Singing lead. Touch wah opens the filter on harder pick strokes.',
    'Studio electric. Chord accents push the wah harder than the quieter strums.'
  ];
  function choosePatch() {
    const replay = source && source === patch && !player.paused;
    if (source && source === patch) stop();
    const bank = instruments[instrument.value];
    const index = preset.selectedIndex;
    // A later bank can add programs without moving other instruments' media URLs.
    const extra = bank.continuation;
    const id = extra && index >= extra.index ? extra.first + (index - extra.index) : bank.first + index;
    const number = String(id).padStart(3, '0');
    const name = instrument.selectedOptions[0].text + ' — ' + preset.value;
    const guitar = bank.slug === 'clean-guitar';
    const take = $('#guitar-take');
    take.hidden = !guitar;
    take.textContent = guitar ? guitarTakes[index] : '';
    $('#sound-intro').hidden = guitar;
    patch = {url: 'audio/patches/' + number + '.mp3?v=' + (guitar ? '047' : '045r3')};
    $('.patch-count').textContent = (index + 1) + ' / ' + bank.presets.length;
    shot.href = 'assets/editors/' + number + '.webp?v=' + (guitar ? '047' : '045');
    shot.setAttribute('aria-label', 'Enlarge ' + name);
    $('img', shot).src = shot.href;
    $('img', shot).alt = name;
    if (replay) play(patch);
    if (document.documentElement.classList.contains('ready')) {
      // Changing a preset produces a shareable link without adding a history entry for each sound.
      const url = new URL(location.href);
      url.searchParams.set('instrument', bank.slug);
      url.searchParams.set('preset', String(index));
      url.hash = 'instruments';
      history.replaceState(null, '', url);
    }
  }

  function chooseInstrument() {
    const bank = instruments[instrument.value];
    preset.replaceChildren(...bank.presets.map(name => new Option(name, name)));
    preset.disabled = previous.disabled = next.disabled = bank.presets.length === 1;
    choosePatch();
  }

  for (const key of Object.keys(instruments)) {
    instrument.add(new Option(key.replace(/^AI /, ''), key));
  }
  const query = new URLSearchParams(location.search);
  instrument.value = Object.keys(instruments).find(key => instruments[key].slug === query.get('instrument')) || 'Virus Synth';
  instrument.addEventListener('change', chooseInstrument);
  preset.addEventListener('change', choosePatch);
  chooseInstrument();
  const initial = Number(query.get('preset'));
  if (Number.isInteger(initial) && initial > 0 && initial < preset.length) {
    preset.selectedIndex = initial;
    choosePatch();
  }
  for (const [button, direction] of [[previous, -1], [next, 1]]) {
    button.addEventListener('click', () => {
      preset.selectedIndex = (preset.selectedIndex + direction + preset.length) % preset.length;
      choosePatch();
    });
  }
  audition.addEventListener('click', () => {
    if (source === patch && !player.paused) stop();
    else play(patch);
  });

  // Decode each level-matched pair only on request. Both channels share one
  // clock, so switching between them never seeks or restarts the phrase.
  const effect = $('#effect');
  const compare = $('#compare');
  const sides = all('#effects .sides button');
  const panel = $('#effects .shot');
  const display = $('video', panel);
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  let auditionPair;
  let wet = true;

  // These are silent captures from the native editors, fed with the A/B clips.
  // Keep the still if the browser can't play WebM or bandwidth is limited.
  function prepareDisplay() {
    if (motion.matches || navigator.connection?.saveData || !display.canPlayType('video/webm; codecs="vp9"'))
      return false;
    const url = 'assets/screenshots/effects/' + effect.value + '.webm?v=046';
    if (display.getAttribute('src') !== url || display.error) display.src = url;
    else display.currentTime = 0;
    display.load();
    return true;
  }

  function hideDisplay() {
    display.pause();
    display.hidden = true;
  }

  display.addEventListener('error', hideDisplay);
  motion.addEventListener?.('change', () => {
    if (motion.matches && auditionPair) {
      auditionPair.animated = false;
      hideDisplay();
    }
  });

  function selectSide(processed) {
    wet = processed;
    sides.forEach((button, i) => {
      const active = Boolean(i) === wet;
      button.setAttribute('aria-pressed', String(active));
      const gain = auditionPair?.nodes[i]?.mix.gain;
      if (gain) gain.setTargetAtTime(Number(active), context.currentTime, .004);
    });
  }

  function stopComparison() {
    if (!auditionPair) return;
    hideDisplay();
    const {nodes, request, frame} = auditionPair;
    auditionPair = null;
    request.abort();
    cancelAnimationFrame(frame);
    nodes.forEach(({sound, mix}) => {
      sound.onended = null;
      sound.stop();
      sound.disconnect();
      mix.disconnect();
    });
    compare.removeAttribute('aria-busy');
    compare.style.removeProperty('--played');
    icon(compare, 'play');
    $('span', compare).textContent = 'Play';
  }

  async function playComparison() {
    spectrumTour.pause();
    stopComparison();
    stop();
    notice.hidden = true;
    const pair = {request: new AbortController(), nodes: [], animated: prepareDisplay()};
    auditionPair = pair;
    compare.setAttribute('aria-busy', 'true');
    $('span', compare).textContent = 'Cancel';
    icon(compare, 'stop');
    try {
      if (!context) {
        context = new (window.AudioContext || window.webkitAudioContext)();
        comparisonOutput = context.createGain();
        comparisonOutput.connect(context.destination);
        updateVolume();
      }
      const prefix = 'audio/inserts/' + effect.value + '-';
      const [dry, processed] = await Promise.all([
        ...['dry', 'wet'].map(async name => {
          const response = await fetch(prefix + name + '.mp3', {signal: pair.request.signal});
          if (!response.ok) throw new Error('Missing effect sample');
          return context.decodeAudioData(await response.arrayBuffer());
        }),
        context.resume()
      ]);
      if (pair !== auditionPair) return;
      const length = Math.min(dry.duration, processed.duration);
      const at = context.currentTime + .035;
      pair.nodes = [dry, processed].map((buffer, i) => {
        const sound = context.createBufferSource();
        sound.buffer = buffer;
        const mix = context.createGain();
        mix.gain.value = Number(Boolean(i) === wet);
        sound.connect(mix);
        mix.connect(comparisonOutput);
        sound.start(at, 0, length);
        return {sound, mix};
      });
      pair.nodes[0].sound.onended = () => {
        if (pair === auditionPair) stopComparison();
      };
      if (pair.animated) {
        display.play().then(() => {
          if (pair === auditionPair && pair.animated) display.hidden = false;
        }).catch(() => { if (pair === auditionPair) hideDisplay(); });
      }
      compare.removeAttribute('aria-busy');
      $('span', compare).textContent = 'Stop';
      function progress() {
        if (pair !== auditionPair) return;
        const elapsed = Math.max(0, context.currentTime - at);
        if (pair.animated && !display.hidden && !display.seeking && !display.ended &&
            Math.abs(display.currentTime - elapsed) > .14) display.currentTime = elapsed;
        const fraction = Math.min(1, elapsed / length);
        compare.style.setProperty('--played', (fraction * 100) + '%');
        pair.frame = requestAnimationFrame(progress);
      }
      progress();
    } catch {
      if (pair === auditionPair) {
        stopComparison();
        warn();
      }
    }
  }

  function showEffect() {
    const entry = studioInserts[effect.selectedIndex];
    const label = entry.name + ' on ' + entry.song;
    $('#effect-title').textContent = entry.song + ' · ' + entry.part;
    $('#effect-hint').textContent = entry.hint;
    panel.href = 'assets/screenshots/effects/' + entry.slug + '.webp?v=046';
    panel.setAttribute('aria-label', 'Enlarge ' + label);
    $('img', panel).src = panel.href;
    $('img', panel).alt = label + ' — insert settings';
  }
  studioInserts.forEach(item => effect.add(new Option(item.name, item.slug)));
  effect.value = studioInserts.find(item => item.slug === query.get('fx'))?.slug || 'delay';
  showEffect();
  effect.addEventListener('change', () => {
    showEffect();
    const url = new URL(location.href);
    url.searchParams.set('fx', effect.value);
    url.hash = 'effects';
    history.replaceState(null, '', url);
    if (auditionPair) playComparison();
  });
  sides.forEach((button, i) => button.addEventListener('click', () => selectSide(Boolean(i))));
  compare.addEventListener('click', () => auditionPair ? stopComparison() : playComparison());
  window.addEventListener('pagehide', stopComparison);

  spectrumTour.addEventListener('play', () => {
    stopComparison();
    stop();
  });
  window.addEventListener('pagehide', () => spectrumTour.pause());

  $('#studio-040').addEventListener('featurechange', () => {
    if ($('#spectrum').hidden) spectrumTour.pause();
    if ($('#effects').hidden) stopComparison();
    if ($('#instruments').hidden && source === patch) stop();
  });

  document.documentElement.classList.add('ready');
})();
