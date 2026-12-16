/* globals instruments, recordings, demoRecordings, studioInserts */
(() => {
  'use strict';

  const $ = (selector, root = document) => root.querySelector(selector);
  const all = (selector, root = document) => Array.from(root.querySelectorAll(selector));
  const icon = (button, name) => $('use', button).setAttribute('href', '#' + name);
  const formatTime = seconds => Math.floor(seconds / 60) + ':' + String(Math.floor(seconds % 60)).padStart(2, '0');
  const player = $('#player');
  const notice = $('#notice');
  const audition = $('#audition');
  const volume = $('.volume input');
  const mutes = all('.mute');
  const instrument = $('#instrument');
  const preset = $('#preset');
  const sleeve = $('.sleeve');
  const tracks = [];
  const library = [];
  const editions = all('.editions a');
  let edition;
  // Highlight the likely desktop installer while keeping all three links usable
  // on any device. This check neither navigates nor sends the platform anywhere.
  const system = navigator.platform || '';
  const platform = /mac/i.test(system) && navigator.maxTouchPoints < 2 ? 'macos'
    : /linux.*(x86_64|amd64)/i.test(system) && !/android/i.test(navigator.userAgent) ? 'linux' : 'windows';
  for (const link of all('.downloads a[data-platform]')) {
    const match = link.dataset.platform === platform;
    link.classList.toggle('primary', match);
    link.classList.toggle('secondary', !match);
  }

  let context;
  let comparisonOutput;
  let selected;
  let source;
  let requested = 0;
  let pendingSeek = null;
  let patch;
  const album = $('.play-all');
  let continuous = false;
  const showAll = $('.show-all');
  showAll.addEventListener('click', () => {
    const expanded = $('#songs').classList.toggle('expanded');
    showAll.setAttribute('aria-expanded', String(expanded));
    showAll.textContent = expanded ? 'Compact view ↑' : 'Show all 10 ↓';
    if (!expanded) {
      $('#songs').scrollTop = selected.row.offsetTop - tracks[0].row.offsetTop;
      $('#listen').scrollIntoView({block: 'nearest'});
    }
  });
  album.addEventListener('click', () => {
    if (continuous && !player.paused) {
      player.pause();
      return;
    }
    const first = continuous && tracks.includes(source) ? source : tracks[0];
    if (!continuous) first.position = 0;
    continuous = true;
    select(first);
    first.row.parentElement.scrollTop = first.row.offsetTop - tracks[0].row.offsetTop;
    play(first);
  });
  let hideNotice;

  function warn() {
    clearTimeout(hideNotice);
    notice.textContent = 'Audio unavailable. Please try again.';
    notice.hidden = false;
    hideNotice = setTimeout(() => { notice.hidden = true; }, 5000);
  }

  // A single audio element owns both players. No audio URL is loaded until Play.
  function showTransport() {
    const active = !player.paused && !player.ended;
    for (const track of tracks) {
      const playing = active && source === track;
      icon(track.start, playing ? 'pause' : 'play');
      track.start.setAttribute('aria-label', (playing ? 'Pause ' : 'Play ') + track.title + ' ' + track.genre);
    }
    album.textContent = continuous ? (active ? 'Pause all' : 'Resume all') : 'Play all';
    const sounding = active && source === patch;
    icon(audition, sounding ? 'stop' : 'play');
    if (!sounding) audition.style.removeProperty('--played');
    $('span', audition).textContent = sounding ? 'Stop sound' : 'Play sound';
  }

  function stop() {
    requested++;
    player.pause();
    source = null;
    pendingSeek = null;
    showTransport();
  }

  // Set the starting position once the decoder has the file's time base.
  // During a drag the waveform follows the pointer immediately, and only the
  // most recent requested position is kept while a previous seek is in flight.
  function applySeek() {
    if (pendingSeek === null || !player.readyState || player.seeking) return;
    const target = pendingSeek;
    pendingSeek = null;
    if (Math.abs(player.currentTime - target) > .005) player.currentTime = target;
  }

  async function play(item) {
    stopComparison();
    if (item === patch) continuous = false;
    notice.hidden = true;
    const request = ++requested;
    if (item !== patch && item.position >= item.seconds) item.position = 0;
    if (source !== item || player.error) {
      player.pause();
      source = item;
      pendingSeek = item.position || null;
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
  for (const event of ['loadedmetadata', 'seeked', 'canplay']) {
    player.addEventListener(event, applySeek);
  }
  player.addEventListener('timeupdate', () => {
    if (source === patch && isFinite(player.duration) && !player.paused) {
      audition.style.setProperty('--played', (100 * player.currentTime / player.duration) + '%');
      return;
    }
    if (pendingSeek !== null) {
      applySeek();
      return;
    }
    if (!source || source === patch || !player.readyState || player.seeking) return;
    source.position = player.ended ? 0 : player.currentTime;
    showPosition(source);
  });
  player.addEventListener('ended', () => {
    if (!player.ended || !source || source === patch) return;
    source.position = 0;
    showPosition(source);
    if (!continuous) return;
    const next = tracks[tracks.indexOf(source) + 1];
    if (!next) {
      continuous = false;
      showTransport();
      return;
    }
    next.position = 0;
    select(next);
    const list = next.row.parentElement;
    const top = next.row.offsetTop - tracks[0].row.offsetTop;
    if (top < list.scrollTop || top + next.row.offsetHeight > list.scrollTop + list.clientHeight)
      list.scrollTop = top;
    play(next);
  });

  function updateVolume() {
    const value = Number(volume.value);
    // Some mobile browsers reserve playback level for the hardware buttons.
    try { player.volume = value / 100; } catch { volume.hidden = true; }
    if (Math.abs(player.volume - value / 100) > .01) volume.hidden = true;
    if (value === 0) player.muted = true;
    const silent = player.muted || !value;
    if (comparisonOutput) {
      comparisonOutput.gain.setTargetAtTime(silent ? 0 : value / 100, context.currentTime, .004);
    }
    volume.style.setProperty('--fill', (silent ? 0 : value) + '%');
    for (const mute of mutes) {
      mute.title = (silent ? 'Unmute ' : 'Mute ') + (mute.closest('.volume') ? 'audio' : 'previews');
      mute.setAttribute('aria-label', mute.title);
      mute.setAttribute('aria-pressed', String(silent));
      icon(mute, silent ? 'muted' : 'speaker');
    }
  }
  for (const mute of mutes) mute.addEventListener('click', () => {
    if (!Number(volume.value)) {
      volume.value = 80;
      player.muted = false;
    } else {
      player.muted = !player.muted;
    }
    updateVolume();
  });
  volume.addEventListener('input', () => {
    player.muted = false;
    updateVolume();
  });
  updateVolume();

  // Reduce the real amplitude envelope to the number of bars that fit this row.
  function resizeWave(track) {
    const canvas = track.canvas;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return;
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const bars = Math.min(track.samples.length, Math.max(1, Math.floor(width / 3)));
    const step = track.samples.length / bars;
    track.bars = Array.from({length: bars}, (_, i) => {
      let sum = 0;
      let peak = 0;
      const left = Math.floor(i * step);
      const right = Math.min(Math.floor((i + 1) * step), track.samples.length);
      for (let j = left; j < right; j++) {
        sum += track.samples[j];
        peak = Math.max(peak, track.samples[j]);
      }
      return (sum / (right - left) * .71 + peak * .29) / 255;
    });
    draw(track);
  }

  function draw(track) {
    if (!track.bars) return;
    const {canvas, bars, position, seconds, hover} = track;
    const ctx = canvas.getContext('2d');
    const {width, height} = canvas;
    const progress = position / seconds;
    const step = width / bars.length;
    const active = track === selected;
    ctx.clearRect(0, 0, width, height);
    bars.forEach((amplitude, i) => {
      const fraction = i / bars.length;
      const played = active && fraction <= progress;
      const highlighted = hover != null && fraction <= hover;
      const h = Math.max(2, Math.round(amplitude * height));
      ctx.fillStyle = played || (active && !progress && hover == null) ? '#ff7042'
        : highlighted ? '#e6d9cd' : active ? '#866052' : '#80817e';
      ctx.fillRect(Math.round(i * step), Math.round((height - h) / 2), Math.round(step * .64), h);
    });
    if (hover != null || (progress && active)) {
      ctx.fillStyle = '#fff7ec';
      ctx.fillRect(Math.floor((hover ?? progress) * (width - 1)), 0, Math.ceil(step / 3), height);
    }
  }

  function showPosition(track) {
    const {position, seconds, range, time, hover} = track;
    const full = formatTime(Math.round(seconds));
    range.value = position;
    range.setAttribute('aria-valuetext', formatTime(position) + ' of ' + full);
    time.textContent = hover != null ? formatTime(hover * seconds) :
      (position > 0 && selected === track ? formatTime(position) : full);
    time.title = 'Duration ' + full;
    draw(track);
  }

  function select(track) {
    if (selected === track) return;
    if (source) stop();
    selected = track;
    sleeve.dataset.art = track.row.dataset.song;
    $('.cover-title', sleeve).textContent = track.title;
    const series = edition === '#covers' ? 'COV' : edition === '#studio-kit' ? 'KIT' : 'MTG';
    $('.edition span', sleeve).textContent = series + ' — ' + String(tracks.indexOf(track) + 1).padStart(2, '0');
    for (const item of tracks) {
      item.row.classList.toggle('current', item === track);
      showPosition(item);
    }
  }

  for (const row of all('.track')) {
    const start = $('.start', row);
    const range = $('input', row);
    const cover = row.hasAttribute('data-cover');
    const track = {
      row, start, range, cover, mix: start.href, save: $('.save', row),
      canvas: $('canvas', row), time: $('time', row),
      title: $('strong', row).textContent,
      genre: (row.dataset.song === 'firestarter' ? '— synth vocal cover of ' :
        cover ? '— instrumental cover of ' : '') + $('small', row).textContent,
      position: 0
    };
    library.push(track);
    start.setAttribute('role', 'button');
    start.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey) return;
      event.preventDefault();
      select(track);
      if (source === track && !player.paused) player.pause();
      else play(track);
    });
    start.addEventListener('keydown', event => {
      if (event.key === ' ') {
        event.preventDefault();
        if (!event.repeat) start.click();
      }
    });
    range.addEventListener('input', () => {
      const time = Number(range.value);
      select(track);
      track.position = time;
      if (source === track) {
        pendingSeek = time;
        applySeek();
      }
      showPosition(track);
    });
    range.addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight', 'ArrowDown', 'ArrowUp'].includes(event.key)) return;
      event.preventDefault();
      range.value = track.position + (['ArrowLeft', 'ArrowDown'].includes(event.key) ? -5 : 5);
      range.dispatchEvent(new Event('input'));
    });
    range.addEventListener('pointermove', event => {
      if (event.pointerType !== 'mouse') return;
      track.hover = Math.min(1, Math.max(0, event.offsetX / range.clientWidth));
      showPosition(track);
    });
    range.addEventListener('pointerleave', () => {
      track.hover = null;
      showPosition(track);
    });
  }

  // The new sessions and the released projects have different performances.
  // Change the recording, waveform, download and timing together without playing.
  function chooseEdition(hash) {
    if (hash === edition) return;
    const covers = hash === '#covers';
    const kit = hash === '#studio-kit';
    const catalog = kit ? recordings : demoRecordings;
    continuous = false;
    if (source) stop();
    selected = null;
    edition = hash;
    for (const link of editions) link.setAttribute('aria-current', String(hash === link.hash));
    tracks.length = 0;
    for (const track of library) {
      const {row, start, save, range} = track;
      row.hidden = track.cover !== covers;
      row.classList.remove('current');
      if (row.hidden) continue;
      const slug = row.dataset.song;
      const project = $('.project-file', row);
      // Covers have a single, versioned project link in the markup.
      if (!track.cover) {
        project.href = 'projects/' + (kit ? 'studio-kit/' : '') + slug + (kit ? '.aims?v=044' : '.aims');
        project.download = track.title + (kit ? ' (Studio Kit)' : '') + '.aims';
        project.title = 'Download ' + track.title + ' as a Mutagen project with bundled sounds (.aims)';
        project.setAttribute('aria-label', project.title);
      }
      const {wave, seconds} = catalog[slug];
      track.samples = Uint8Array.from(atob(wave), c => c.charCodeAt(0));
      track.seconds = seconds;
      track.position = 0;
      track.hover = null;
      range.max = seconds;
      start.href = kit ? 'audio/' + slug + '.mp3?v=044' : track.mix;
      track.url = start.href;
      if (save) {
        save.href = track.url;
        save.download = track.title + (kit ? ' (Studio Kit)' : ' (New mix)') + '.mp3';
        save.title = 'Download ' + save.download;
        save.setAttribute('aria-label', save.title);
      }
      tracks.push(track);
    }
    $('#listen-title').textContent = covers ? 'Mutagen covers' : 'Phase Lines';
    $('.runtime').textContent = formatTime(Math.round(tracks.reduce((sum, item) => sum + item.seconds, 0)));
    $('.session-note').textContent = covers ? 'Firestarter uses Virus Synth vocals. Its .aims needs v0.4.5. Some projects use alternate kits.'
      : kit ? 'Included in v0.4.4 · File → Demo Songs' : 'Guest synths on MP3 · Bundled sounds in .aims';
    $('.projects').href = kit ? 'audio/phase-lines-projects.zip?v=044' : 'projects/phase-lines.zip';
    $('.projects').download = kit ? 'Phase Lines - Studio Kit.zip' : 'Phase Lines - Portable Projects.zip';
    $('.projects').hidden = covers;
    $('.cover-bank').hidden = !covers;
    showAll.hidden = covers;
    showAll.textContent = 'Show all 10 ↓';
    showAll.setAttribute('aria-expanded', 'false');
    $('#songs').classList.remove('expanded');
    $('#songs').scrollTop = 0;
    const requestedCover = covers && new URLSearchParams(location.search).get('cover');
    select(tracks.find(track => track.row.dataset.song === requestedCover) || tracks[0]);
    showTransport();
    tracks.forEach(resizeWave);
  }

  for (const link of editions) link.addEventListener('click', event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (location.hash !== link.hash) history.pushState(null, '', link.hash);
    chooseEdition(link.hash);
  });
  function restoreEdition() {
    const hash = location.hash === '#listen' ? '#covers' : location.hash;
    if (!editions.some(link => link.hash === hash)) return;
    chooseEdition(hash);
    $('#listen').scrollIntoView({block: 'start'});
  }
  window.addEventListener('hashchange', restoreEdition);
  chooseEdition(editions.find(link => link.hash === location.hash)?.hash || '#covers');

  // Each patch has its own five-second excerpt and matching editor capture.
  const shot = $('#instruments .shot');
  const previous = $('#previous');
  const next = $('#next-preset');
  function choosePatch() {
    const replay = source && source === patch && !player.paused;
    if (source && source === patch) stop();
    const bank = instruments[instrument.value];
    const index = preset.selectedIndex;
    const number = String(bank.first + index).padStart(3, '0');
    const name = instrument.selectedOptions[0].text + ' — ' + preset.value;
    patch = {url: 'audio/patches/' + number + '.mp3?v=044'};
    $('.patch-count').textContent = (index + 1) + ' / ' + bank.presets.length;
    shot.href = 'assets/editors/' + number + '.webp';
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
  let auditionPair;
  let wet = true;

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
    stopComparison();
    continuous = false;
    stop();
    notice.hidden = true;
    const pair = {request: new AbortController(), nodes: []};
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
      compare.removeAttribute('aria-busy');
      $('span', compare).textContent = 'Stop';
      function progress() {
        if (pair !== auditionPair) return;
        const fraction = Math.min(1, Math.max(0, (context.currentTime - at) / length));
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
    panel.href = 'assets/screenshots/effects/' + entry.slug + '.webp';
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


  $('#studio-040').addEventListener('featurechange', () => {
    if ($('#effects').hidden) stopComparison();
    if ($('#instruments').hidden && source === patch) stop();
  });

  document.documentElement.classList.add('ready');
  const layout = () => tracks.forEach(resizeWave);
  layout();
  restoreEdition();
  if (window.ResizeObserver) new ResizeObserver(layout).observe($('.playlist'));
  else window.addEventListener('resize', layout);
})();
