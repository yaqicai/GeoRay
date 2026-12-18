/* Page behaviour: nav state, reveal on scroll, lightbox, BibTeX copy, pending links. */
(function () {
  'use strict';
  const $ = (s) => document.querySelector(s);
  const $$ = (s) => [...document.querySelectorAll(s)];

  // Sticky nav border
  const nav = $('.nav');
  const onScroll = () => nav.classList.toggle('is-scrolled', window.scrollY > 8);
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  // Reveal on scroll
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('is-in'); io.unobserve(e.target); } });
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.08 });
    $$('.reveal').forEach((n) => io.observe(n));

    // Active section in nav
    const links = $$('.nav__links a');
    const map = new Map(links.map((a) => [a.getAttribute('href').slice(1), a]));
    const spy = new IntersectionObserver((entries) => {
      entries.forEach((e) => {
        if (!e.isIntersecting) return;
        links.forEach((a) => a.classList.remove('is-active'));
        map.get(e.target.id)?.classList.add('is-active');
      });
    }, { rootMargin: '-45% 0px -50% 0px' });
    map.forEach((_, id) => { const s = document.getElementById(id); if (s) spy.observe(s); });
  } else {
    $$('.reveal').forEach((n) => n.classList.add('is-in'));
  }

  // Toast
  const toast = $('#toast');
  let toastTimer;
  function say(msg) {
    toast.textContent = msg;
    toast.classList.add('is-on');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove('is-on'), 2200);
  }

  // Links that are not public yet
  $$('.is-pending').forEach((a) => a.addEventListener('click', (e) => {
    if (a.getAttribute('href') === '#') { e.preventDefault(); say(a.dataset.soon || 'Coming soon'); }
  }));

  // BibTeX copy
  $('#copy-bib')?.addEventListener('click', async () => {
    const text = $('#bib').innerText;
    try {
      await navigator.clipboard.writeText(text);
    } catch (_) {
      const r = document.createRange(); r.selectNodeContents($('#bib'));
      const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r); document.execCommand('copy'); sel.removeAllRanges();
    }
    say('BibTeX copied');
  });

  // Lightbox
  const box = $('#lightbox'), boxImg = box.querySelector('img');
  let opener = null;
  const close = () => { box.hidden = true; document.body.style.overflow = ''; opener?.focus(); };
  const zoom = (src, alt, from) => {
    opener = from || document.activeElement || null;
    boxImg.src = src;
    boxImg.alt = alt || '';
    box.hidden = false;
    document.body.style.overflow = 'hidden';
    box.querySelector('.lightbox__close').focus();
  };
  window.GEORAY_ZOOM = zoom;
  $$('[data-zoom]').forEach((b) => b.addEventListener('click', () => zoom(b.dataset.zoom, b.querySelector('img')?.alt, b)));

  // Scan / edge comparison slider
  $$('.cmp').forEach((c) => {
    const r = c.querySelector('input');
    const set = () => c.style.setProperty('--x', r.value + '%');
    r.addEventListener('input', set);
    set();
  });
  box.addEventListener('click', close);
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !box.hidden) close(); });
})();
