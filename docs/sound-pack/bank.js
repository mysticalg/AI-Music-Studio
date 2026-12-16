/* The same catalogue runs on Pages and directly from an extracted ZIP. */
(() => {
  'use strict';
  const $ = selector => document.querySelector(selector);
  const audio = $('audio');
  const query = $('#q');
  const instrument = $('#instrument');
  const list = $('#sounds');
  const archive = location.protocol === 'file:';
  if (archive) {
    $('.pack').hidden = true;
    $('.back').hidden = true;
    $('.brand').href = 'https://mysticalg.github.io/AI-Music-Studio/#covers';
    // Browsers can treat neighbouring file: URLs as separate origins.
    // Bundling the bytes offline lets the same download buttons work there.
    const local = document.createElement('script');
    local.src = 'local-files.js';
    local.addEventListener('load', () => {
      for (const link of document.querySelectorAll('a[data-file]')) {
        const data = window.localPatches[link.dataset.file];
        if (data) link.href = 'data:application/octet-stream;base64,' + data;
      }
    });
    document.head.append(local);
  }
  const names = ['', ...new Set(patches.map(s => s.bank))];
  const rows = new Map();
  const buttons = new Map();
  let bank = '', current = null, session = 0, nextSeek = null;

  function el(tag, className = '', text = '') {
    const element = document.createElement(tag);
    element.className = className;
    element.textContent = text;
    return element;
  }
  function svg(name) {
    const ns = 'http://www.w3.org/2000/svg';
    const icon = document.createElementNS(ns, 'svg');
    icon.setAttribute('aria-hidden', 'true');
    const use = document.createElementNS(ns, 'use');
    use.setAttribute('href', '#' + name);
    icon.append(use);
    return icon;
  }
  function time(s) {
    return Math.floor(s / 60) + ':' + String(Math.floor(s % 60)).padStart(2, '0');
  }
  function setProgress(row, fraction) {
    fraction = Math.min(1, Math.max(0, fraction || 0));
    row.slider.value = Math.round(fraction * 1000);
    const elapsed = time(fraction * row.patch.seconds);
    row.slider.setAttribute('aria-valuetext', elapsed + ' of ' + time(row.patch.seconds));
    row.progress.setAttribute('width', 188 * fraction);
    row.clock.textContent = fraction ? elapsed : time(row.patch.seconds);
  }
  function setPlaying(row, playing) {
    row.li.classList.toggle('playing', playing);
    const label = (playing ? 'Pause ' : 'Play ') + row.patch.title + ' · ' + row.patch.bank;
    row.toggle.setAttribute('aria-label', label);
    row.toggle.title = label;
  }
  function stop() {
    ++session;
    audio.pause();
    if (current) {
      current.li.classList.remove('active');
      setPlaying(current, false);
      setProgress(current, 0);
    }
    current = null;
    nextSeek = null;
  }
  function fail() {
    if (!current) return;
    $('#error').textContent = 'Couldn’t play ' + current.patch.title + '. Check that the Listen folder is available, then try again.';
    stop();
  }
  function play(row, fraction) {
    $('#error').textContent = '';
    if (row !== current) {
      stop();
      current = row;
      row.li.classList.add('active');
      audio.src = row.patch.audio;
    }
    if (fraction !== undefined) {
      nextSeek = fraction;
      if (audio.readyState) {
        audio.currentTime = audio.duration * nextSeek;
        nextSeek = null;
      }
      setProgress(row, fraction);
    }
    const ticket = ++session;
    audio.play().catch(e => {
      if (ticket === session && e.name !== 'AbortError') fail();
    });
  }
  audio.addEventListener('loadedmetadata', () => {
    if (current && nextSeek !== null) {
      audio.currentTime = nextSeek * audio.duration;
      nextSeek = null;
    }
  });
  audio.addEventListener('timeupdate', () => {
    if (current && audio.duration && nextSeek === null) setProgress(current, audio.currentTime / audio.duration);
  });
  audio.addEventListener('play', () => current && setPlaying(current, !audio.paused));
  audio.addEventListener('pause', () => current && setPlaying(current, !audio.paused));
  audio.addEventListener('ended', () => { if (audio.ended) stop(); });
  audio.addEventListener('error', () => { if (audio.error) fail(); });
  window.addEventListener('pagehide', stop);

  function addRow(p, index) {
    const li = el('li');
    li.id = p.id;
    const cell = el('div', 'patch');
    const toggle = el('button', 'play');
    const labels = el('div');
    labels.append(el('h2', 'name', p.title), el('p', 'meta', p.instrument + ' · ' + p.bank));
    cell.append(toggle, labels);
    const audition = el('div', 'audition');
    const wave = el('div', 'wave');
    const path = p.wave.map((h, i) => 'M' + (i * 2 + 1) + ' ' + (32 - Math.max(1.5, h / 2)) + 'V' + (32 + Math.max(1.5, h / 2))).join('');
    const clip = 'progress-' + index;
    wave.innerHTML = '<svg aria-hidden="true" viewBox="0 0 188 64" preserveAspectRatio="none"><clipPath id="' + clip + '"><rect height="64" width="0"/></clipPath><path d="' + path + '"/><path d="' + path + '" stroke="#ff693d" clip-path="url(#' + clip + ')"/></svg>';
    const progress = wave.querySelector('rect');
    const slider = el('input');
    Object.assign(slider, {type:'range', min:0, max:1000, step:1, value:0});
    slider.setAttribute('aria-label', 'Seek in ' + p.title + ' · ' + p.bank);
    const clock = el('span', 'duration');
    wave.append(slider);
    audition.append(wave, clock);
    const chain = el('div', 'chain');
    (p.fx.length ? p.fx : ['Dry instrument']).forEach((fx, i) => {
      if (i) chain.append(el('i', '', '›'));
      chain.append(document.createTextNode(fx));
    });
    const links = el('div', 'links');
    for (const [label, description, source] of [
      ['Sound + FX', 'Mutagen .aims track with insert effects', p.wet],
      ['Dry VST3', 'instrument .vstpreset', p.dry]
    ]) {
      const link = el('a');
      if (archive) link.dataset.file = source;
      link.href = source.split('/').map(encodeURIComponent).join('/');
      link.download = source.split('/').pop();
      link.title = 'Download ' + p.title + ' · ' + description;
      link.setAttribute('aria-label', link.title);
      link.append(svg('get'), document.createTextNode(label));
      links.append(link);
    }
    li.append(cell, audition, chain, links);
    list.append(li);
    const row = {patch:p, li, toggle, progress, slider, clock,
      search:[p.title, p.instrument, p.bank, ...p.fx].join(' ').toLowerCase()};
    rows.set(p.id, row);
    setPlaying(row, false);
    setProgress(row, 0);
    toggle.addEventListener('click', () => {
      if (current === row && !audio.paused) audio.pause();
      else play(row);
    });
    slider.addEventListener('input', () => play(row, Number(slider.value) / 1000));
    slider.addEventListener('keydown', e => {
      if (!['ArrowRight', 'ArrowLeft'].includes(e.key)) return;
      e.preventDefault();
      const value = Number(slider.value) / 1000 + (e.key === 'ArrowRight' ? 0.25 : -0.25) / p.seconds;
      play(row, Math.max(0, Math.min(.999, value)));
    });
  }
  function filter() {
    const terms = query.value.toLowerCase().trim().split(/\s+/);
    let total = 0;
    for (const [name, button] of buttons) button.setAttribute('aria-pressed', String(bank === name));
    for (const row of rows.values()) {
      const visible = (!bank || row.patch.bank === bank) &&
        (!instrument.value || row.patch.instrument === instrument.value) &&
        terms.every(term => row.search.includes(term));
      row.li.hidden = !visible;
      if (visible) ++total;
      else if (current === row) stop();
    }
    $('#summary').textContent = total + (total === 1 ? ' sound' : ' sounds');
    $('#empty').hidden = total > 0;
    $('#error').textContent = '';
  }
  for (const name of [...new Set(patches.map(p => p.instrument))].sort()) {
    instrument.add(new Option(name, name));
  }
  for (const name of names) {
    const btn = el('button');
    buttons.set(name, btn);
    if (!name || name === 'Guitar variations') {
      btn.append(svg(name ? 'guitar' : 'all'));
    } else {
      const art = el('img');
      art.src = 'sleeves/' + name.toLowerCase().replaceAll(' ', '-') + '.webp';
      art.alt = '';
      btn.append(art);
    }
    const count = patches.filter(p => !name || p.bank === name).length;
    btn.append(el('span', '', name || 'All'), el('span', 'count', String(count)));
    btn.addEventListener('click', () => { bank = name; filter(); });
    $('#banks').append(btn);
  }
  patches.forEach(addRow);
  query.addEventListener('input', filter);
  instrument.addEventListener('change', filter);
  $('#empty button').addEventListener('click', () => {
    bank = query.value = instrument.value = '';
    filter();
    query.focus();
  });
  filter();
})();
