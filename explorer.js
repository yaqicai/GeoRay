/* Panel explorer: compare one scan across backbones.
   Markup: <div class="xp" data-explorer="energy" data-row="0" data-model="lingbot"
                [data-autoplay="true"] [data-compact="true"]></div>
   Panels come from GEORAY_DATA.panels[<set>]; images live at <dir>/r<row>_<id>.webp.
   Clicking a large tile opens it full size (GEORAY_ZOOM, app.js). */
(function () {
  'use strict';
  const D = window.GEORAY_DATA;
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const el = (tag, cls, attrs) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (attrs) for (const k in attrs) n.setAttribute(k, attrs[k]);
    return n;
  };

  function Explorer(root) {
    const set = D.panels[root.dataset.explorer];
    if (!set) return;
    const compact = root.dataset.compact === 'true';
    const src = (row, id) => `${set.dir}/r${row}_${id}.webp`;
    const state = {
      row: Math.min(+root.dataset.row || 0, set.rows.length - 1),
      model: set.models.includes(root.dataset.model) ? root.dataset.model : set.models[set.models.length - 1]
    };
    let timer = null, visible = false, userTook = false;

    root.classList.toggle('xp--compact', compact);
    root.innerHTML = '';

    // Sample chips
    let chips;
    if (!compact && set.rows.length > 1) {
      chips = el('div', 'xp__rows', { role: 'group', 'aria-label': 'Choose a scan' });
      set.rows.forEach((label, i) => {
        const b = el('button', 'xp__chip', { type: 'button' });
        b.textContent = label;
        b.addEventListener('click', () => { takeOver(); setRow(i); });
        chips.append(b);
      });
      root.append(chips);
    }

    // Stage: reference tiles + the switchable main tile
    const stage = el('div', 'xp__stage');
    const refs = set.refs.map((id) => {
      const f = el('figure', 'xp__ref');
      const img = el('img', '', { alt: set.refLabel[id] || id, decoding: 'async' });
      img.addEventListener('load', () => fit(f, img));
      const cap = el('figcaption');
      cap.textContent = set.refLabel[id] || id;
      f.append(img, cap);
      img.classList.add('xp__zoom');
      zoomable(img, () => window.GEORAY_ZOOM?.(img.src, img.alt), `Enlarge ${img.alt}`);
      return { id, f, img };
    });
    const main = el('figure', 'xp__main');
    const layers = el('div', 'xp__layers');
    const tag = el('figcaption', compact ? 'xp__tag' : 'xp__cap');
    main.append(layers, tag);
    layers.classList.add('xp__zoom');
    zoomable(layers, () => {
      takeOver();
      const on = layers.querySelector('.is-on');
      if (on) window.GEORAY_ZOOM?.(on.src, on.alt);
    }, 'Enlarge the selected map');
    if (compact) {
      refs.forEach((r) => main.append(r.f));
    } else {
      refs.forEach((r) => stage.append(r.f));
    }
    stage.append(main);
    root.append(stage);

    // Model selector: thumbnails, or a segmented control in compact mode
    const strip = el('div', compact ? 'xp__seg' : 'xp__strip', { role: 'group', 'aria-label': 'Choose a model' });
    if (compact) strip.style.gridTemplateColumns = `repeat(${set.models.length}, 1fr)`;
    const buttons = {};
    set.models.forEach((id) => {
      const m = D.models[id];
      const b = el('button', 'xp__model', { type: 'button', 'data-family': m.family });
      b.style.setProperty('--c', m.color);
      if (!compact) b.append(el('img', '', { alt: '', loading: 'lazy', decoding: 'async' }));
      const name = el('span', 'xp__name');
      name.innerHTML = `<i></i>${m.name}`;
      b.append(name);
      if (compact) b.append(el('span', 'xp__progress'));
      b.addEventListener('click', () => { takeOver(); setModel(id); });
      strip.append(b);
      buttons[id] = b;
    });
    root.append(strip);

    root.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
      const i = set.models.indexOf(state.model);
      const j = (i + (e.key === 'ArrowRight' ? 1 : -1) + set.models.length) % set.models.length;
      takeOver(); setModel(set.models[j]); buttons[set.models[j]].focus();
      e.preventDefault();
    });

    // Click, Enter or Space opens the image full size.
    function zoomable(node, open, label) {
      node.setAttribute('tabindex', '0');
      node.setAttribute('role', 'button');
      node.setAttribute('aria-label', label);
      node.addEventListener('click', open);
      node.addEventListener('keydown', (e) => {
        if (e.key !== 'Enter' && e.key !== ' ') return;
        e.preventDefault(); e.stopPropagation(); open();
      });
    }

    function fit(fig, img) {
      if (img.naturalWidth) fig.style.flexGrow = (img.naturalWidth / img.naturalHeight).toFixed(3);
    }

    function setRow(i) {
      state.row = i;
      if (chips) [...chips.children].forEach((c, k) => c.setAttribute('aria-pressed', String(k === i)));
      refs.forEach((r) => { r.img.src = src(i, r.id); });
      layers.innerHTML = '';
      set.models.forEach((id, k) => {
        const img = el('img', 'xp__layer', { alt: `${D.models[id].full}, ${set.rows[i]}`, decoding: 'async' });
        img.dataset.id = id;
        img.src = src(i, id);
        if (k === 0 && !compact) img.addEventListener('load', () => fit(main, img));
        layers.append(img);
        if (!compact) buttons[id].querySelector('img').src = src(i, id);
      });
      setModel(state.model, true);
    }

    function setModel(id, silent) {
      state.model = id;
      [...layers.children].forEach((img) => {
        const on = img.dataset.id === id;
        img.classList.toggle('is-on', on);
        if (on) img.removeAttribute('aria-hidden'); else img.setAttribute('aria-hidden', 'true');
      });
      for (const k in buttons) buttons[k].setAttribute('aria-pressed', String(k === id));
      const m = D.models[id];
      const v = set.values?.[state.row]?.[set.models.indexOf(id)];
      tag.innerHTML = `<i style="background:${m.color}"></i><b>${m.full}</b><span>${m.tag}</span>` +
        (v === undefined ? '' : `<span>${set.valueLabel} <b>${v.toFixed(2)}</b></span>`);
      if (compact && !silent) restartProgress();
    }

    // Autoplay (hero only): cycles models until the visitor interacts.
    function restartProgress() {
      Object.values(buttons).forEach((b) => b.classList.remove('is-running'));
      if (!timer) return;
      void buttons[state.model].offsetWidth;
      buttons[state.model].classList.add('is-running');
    }
    function tick() {
      const i = set.models.indexOf(state.model);
      setModel(set.models[(i + 1) % set.models.length]);
    }
    function play() {
      if (timer || userTook || held || !visible || reduceMotion) return;
      timer = setInterval(tick, 2200);
      restartProgress();
    }
    function pause() {
      clearInterval(timer); timer = null;
      restartProgress();
    }
    function takeOver() { userTook = true; pause(); }
    // Hovering or focusing the explorer holds the autoplay; leaving resumes it.
    let held = false;
    const hold = () => { held = true; pause(); };
    const release = () => { held = false; play(); };
    root.addEventListener('mouseenter', hold);
    root.addEventListener('mouseleave', release);
    root.addEventListener('focusin', hold);
    root.addEventListener('focusout', (e) => { if (!root.contains(e.relatedTarget)) release(); });

    setRow(state.row);

    if (root.dataset.autoplay === 'true' && 'IntersectionObserver' in window) {
      new IntersectionObserver((entries) => {
        visible = entries[0].isIntersecting;
        visible ? play() : pause();
      }, { threshold: 0.35 }).observe(root);
      document.addEventListener('visibilitychange', () => (document.hidden ? pause() : play()));
    }
  }

  document.querySelectorAll('[data-explorer]').forEach(Explorer);
})();
