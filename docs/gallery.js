(() => {
  'use strict';

  const gallery = document.querySelector('.studio');
  const panels = Array.from(gallery.querySelectorAll('.feature'));
  const links = Array.from(gallery.querySelectorAll('.tabs a'));
  const defaultId = panels[0].id;

  // Keep the versioned link from the release notes pointing to the arrangement.
  function featureFor(hash) {
    const id = hash === '#studio-040' ? 'sequencer' : hash.slice(1);
    return panels.find(panel => panel.id === id);
  }

  function open(panel, scroll) {
    for (const section of panels) section.hidden = section !== panel;
    for (const link of links) link.setAttribute('aria-current', String(link.hash === '#' + panel.id));
    gallery.dispatchEvent(new Event('featurechange'));
    if (scroll) gallery.scrollIntoView({block: 'start'});
  }

  for (const link of document.querySelectorAll('a[href^="#"]')) {
    const panel = featureFor(link.hash);
    if (!panel) continue;
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      if (location.hash !== link.hash) history.pushState(null, '', link.hash);
      open(panel, !link.closest('.tabs'));
    });
  }
  function restore() {
    const panel = featureFor(location.hash);
    if (panel) open(panel, true);
    else if (!location.hash) open(document.getElementById(defaultId), false);
  }
  window.addEventListener('hashchange', restore);
  open(panels[0], false);
  gallery.classList.add('interactive');
  restore();

  const dialog = document.querySelector('dialog');
  const picture = dialog.querySelector('.picture');
  const image = picture.querySelector('img');
  const zoom = dialog.querySelector('.zoom-size');
  function setZoom(full) {
    picture.classList.toggle('actual', full);
    zoom.textContent = full ? 'Fit to screen' : 'Actual size';
    picture.scrollTo(0, 0);
  }
  function canZoom() {
    zoom.hidden = image.naturalWidth <= innerWidth * .95 && image.naturalHeight <= innerHeight * .94 - 50;
    if (zoom.hidden) setZoom(false);
  }
  image.addEventListener('load', canZoom);
  window.addEventListener('resize', () => { if (dialog.open) canZoom(); });
  for (const link of document.querySelectorAll('.shot')) {
    link.addEventListener('click', event => {
      if (!dialog.showModal || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      setZoom(false);
      const label = link.querySelector('img').alt;
      dialog.querySelector('#picture-caption').textContent = label;
      image.src = link.href;
      image.alt = label;
      dialog.showModal();
    });
  }
  zoom.addEventListener('click', () => setZoom(!picture.classList.contains('actual')));
  image.addEventListener('click', () => {
    if (zoom.hidden) dialog.close();
    else zoom.click();
  });
  dialog.addEventListener('click', event => {
    if (event.target === dialog) dialog.close();
  });
})();
