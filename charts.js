/* Charts and tables, drawn from GEORAY_DATA with plain SVG/DOM. */
(function () {
  'use strict';
  const D = window.GEORAY_DATA;
  const M = D.models;
  const NS = 'http://www.w3.org/2000/svg';
  const $ = (s) => document.querySelector(s);
  const svg = (tag, attrs, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.append(n);
    return n;
  };
  const fmt = (v, d = 1) => Number(v).toFixed(d);
  const emph = (id) => id === 'lingbot' || id === 'georay';

  function legend(host, ids) {
    if (!host) return;
    host.innerHTML = ids.map((id) =>
      `<span class="lg${emph(id) ? ' lg--em' : ''}"><i style="background:${M[id].color}"></i>${M[id].name}</span>`).join('');
  }

  // Redraw on container resize
  function responsive(host, draw) {
    if (!host) return;
    let w = 0;
    const run = () => { const nw = host.clientWidth; if (nw && nw !== w) { w = nw; draw(w); } };
    if ('ResizeObserver' in window) new ResizeObserver(run).observe(host);
    run();
    return () => { w = 0; run(); };
  }

  /* ---------- 1. AP vs IoU threshold ---------- */
  (function apIou() {
    const host = $('#chart-apiou');
    if (!host) return;
    const T = D.apIou.thresholds;
    const opts = { setting: 'single', view: 'gap' };
    const tip = document.createElement('div');
    tip.className = 'tip';
    host.append(tip);
    const title = $('#title-apiou');

    const draw = (W) => {
      host.querySelector('svg')?.remove();
      const raw = D.apIou[opts.setting];
      const ids = Object.keys(raw);
      const gap = opts.view === 'gap';
      const data = {};
      ids.forEach((id) => { data[id] = raw[id].map((v, i) => (gap ? v - raw.dinov2[i] : v)); });
      const sign = (v) => (gap && v > 0 ? '+' : '') + fmt(v);
      if (title) title.textContent = gap ? 'AP gain over DINOv2, by IoU threshold' : 'AP by IoU threshold';
      legend($('#legend-apiou'), ids);
      let lo = 0, hi = 90, step = 15;
      if (gap) {
        const all = ids.flatMap((id) => data[id]);
        lo = Math.min(-2, Math.floor(Math.min(...all) / 2) * 2);
        hi = Math.ceil(Math.max(...all) / 2) * 2;
        step = hi - lo > 12 ? 4 : 2;
      }
      const H = Math.max(260, Math.min(340, W * 0.62));
      const P = { l: 38, r: 92, t: 12, b: 34 };
      const x = (i) => P.l + (i / (T.length - 1)) * (W - P.l - P.r);
      const y = (v) => P.t + (1 - (v - lo) / (hi - lo)) * (H - P.t - P.b);
      const s = svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: 'svgc' });
      host.prepend(s);
      for (let v = lo; v <= hi + 1e-9; v += step) {
        svg('line', { x1: P.l, x2: W - P.r, y1: y(v), y2: y(v), class: v === 0 && gap ? 'zero' : 'grid' }, s);
        svg('text', { x: P.l - 8, y: y(v) + 4, class: 'ax', 'text-anchor': 'end' }, s).textContent = gap && v > 0 ? `+${v}` : v;
      }
      T.forEach((t, i) => {
        if (i % 1 === 0 && (W > 420 || i % 2 === 0))
          svg('text', { x: x(i), y: H - P.b + 20, class: 'ax', 'text-anchor': 'middle' }, s).textContent = t.toFixed(2);
      });
      svg('text', { x: W - P.r, y: H - 2, class: 'ax ax--title', 'text-anchor': 'end' }, s).textContent = 'IoU threshold →';
      // draw de-emphasized first
      const order = ids.slice().sort((a, b) => emph(a) - emph(b));
      order.forEach((id) => {
        const d = data[id].map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join('');
        svg('path', { d, class: `line${emph(id) ? ' line--em' : ''}`, stroke: M[id].color }, s);
        const last = data[id].length - 1;
        svg('circle', { cx: x(last), cy: y(data[id][last]), r: emph(id) ? 3.5 : 2.5, fill: M[id].color }, s);
      });
      // end labels, de-overlapped
      const ends = ids.map((id) => ({ id, v: data[id][T.length - 1], y: y(data[id][T.length - 1]) }))
        .sort((a, b) => a.y - b.y);
      for (let i = 1; i < ends.length; i++) if (ends[i].y - ends[i - 1].y < 13) ends[i].y = ends[i - 1].y + 13;
      ends.forEach((e) => {
        const t = svg('text', { x: W - P.r + 8, y: e.y + 4, class: `endl${emph(e.id) ? ' endl--em' : ''}` }, s);
        t.textContent = gap && e.id === 'dinov2' ? 'DINOv2 (ref.)' : `${M[e.id].name} ${sign(e.v)}`;
      });
      // gap view: mark LingBot at IoU 0.90, the threshold quoted in the highlights
      const i90 = T.findIndex((t) => Math.abs(t - 0.9) < 1e-6);
      if (gap && i90 >= 0 && data.lingbot) {
        const v = data.lingbot[i90];
        svg('circle', { cx: x(i90), cy: y(v), r: 3.5, fill: M.lingbot.color }, s);
        svg('text', { x: x(i90), y: y(v) - 9, class: 'endl endl--em', 'text-anchor': 'middle' }, s)
          .textContent = `${sign(v)} at 0.90`;
      }
      // hover guide
      const guide = svg('line', { y1: P.t, y2: H - P.b, class: 'guide' }, s);
      const hit = svg('rect', { x: P.l, y: 0, width: W - P.l - P.r, height: H, fill: 'transparent' }, s);
      const move = (ev) => {
        const r = s.getBoundingClientRect();
        const px = (ev.touches ? ev.touches[0].clientX : ev.clientX) - r.left;
        const i = Math.max(0, Math.min(T.length - 1, Math.round(((px - P.l) / (W - P.l - P.r)) * (T.length - 1))));
        guide.setAttribute('x1', x(i)); guide.setAttribute('x2', x(i)); guide.style.opacity = 1;
        const rows = ids.slice().sort((a, b) => data[b][i] - data[a][i])
          .map((id) => `<div><i style="background:${M[id].color}"></i>${M[id].name}<b>${fmt(raw[id][i])}${gap && id !== 'dinov2' ? `<small>${sign(data[id][i])}</small>` : ''}</b></div>`).join('');
        tip.innerHTML = `<p>AP at IoU ${T[i].toFixed(2)}</p>${rows}`;
        tip.style.opacity = 1;
        const left = x(i) + 14 + 170 > W ? x(i) - 14 - 170 : x(i) + 14;
        tip.style.left = `${left}px`; tip.style.top = `${P.t + 6}px`;
      };
      const leave = () => { guide.style.opacity = 0; tip.style.opacity = 0; };
      hit.addEventListener('mousemove', move);
      hit.addEventListener('touchstart', move, { passive: true });
      hit.addEventListener('mouseleave', leave);
    };
    const redraw = responsive(host, draw);
    document.querySelectorAll('[data-chart-toggle="apIou"]').forEach((group) => {
      const all = [...group.querySelectorAll('button')];
      all.forEach((b) => b.addEventListener('click', () => {
        opts[group.dataset.key] = b.dataset.value;
        all.forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
        redraw();
      }));
    });
  })();

  /* ---------- 2. Oracle table ---------- */
  (function oracle() {
    const host = $('#oracle-table');
    if (!host) return;
    const o = D.oracle;
    const head = o.order.map((id) => `<th class="${emph(id) ? 'em' : ''}">${M[id].name}</th>`).join('');
    const body = o.rows.map((r) => {
      const best = Math.max(...r.values);
      return `<tr><th scope="row">${r.label}</th>${r.values.map((v, i) =>
        `<td class="${v === best ? 'best' : ''} ${emph(o.order[i]) ? 'em' : ''}">${fmt(v)}</td>`).join('')}</tr>`;
    }).join('');
    host.innerHTML = `<table class="mini mini--oracle"><thead><tr><th>mAP, single</th>${head}</tr></thead><tbody>${body}</tbody></table>`;
  })();

  /* ---------- 3. Probe bars: every metric on the same 0..1 axis ---------- */
  (function probes() {
    const host = $('#chart-probes');
    if (!host) return;
    const P = D.probes;
    legend($('#legend-probes'), P.order);
    host.innerHTML = P.groups.map((g) => `
      <div class="pg"><p class="pg__title">${g.title}</p>
      ${g.items.map((it) => {
        const hi = Math.max(...it.values);
        return `<div class="pr"><div class="pr__label">${it.label} <span>${it.unit}</span></div>
          ${it.values.map((v, i) => {
            const id = P.order[i];
            return `<div class="pb${v === hi ? ' pb--best' : ''}" title="${M[id].name}: ${fmt(v, 3)}"><span class="pb__name">${M[id].name}</span>
              <span class="pb__track"><span class="pb__bar" style="width:${v * 100}%;background:${M[id].color}"></span></span>
              <span class="pb__val">${fmt(v, 3)}</span></div>`;
          }).join('')}</div>`;
      }).join('')}</div>`).join('');
  })();

  /* ---------- 4. Single vs mixed dumbbell ---------- */
  (function dumbbell() {
    const host = $('#chart-dumbbell');
    if (!host) return;
    const lo = 52, hi = 68;
    const pos = (v) => ((v - lo) / (hi - lo)) * 100;
    host.innerHTML = D.singleMixed.map((r) => `
      <div class="db${emph(r.id) ? ' db--em' : ''}" style="--c:${M[r.id].color}">
        <span class="db__name">${M[r.id].name}</span>
        <span class="db__track">
          <span class="db__bar" style="left:${pos(r.single)}%;width:${pos(r.mixed) - pos(r.single)}%"></span>
          <span class="db__dot db__dot--s" style="left:${pos(r.single)}%" title="single ${r.single}"></span>
          <span class="db__dot" style="left:${pos(r.mixed)}%" title="mixed ${r.mixed}"></span>
        </span>
        <span class="db__val">${fmt(r.single)} → <b>${fmt(r.mixed)}</b></span>
      </div>`).join('') +
      `<div class="db__axis"><span></span><span class="db__ticks"><i style="left:0">${lo}</i><i style="left:50%">${(lo + hi) / 2}</i><i style="left:100%">${hi}</i></span><span></span></div>
       <p class="db__key"><i class="db__dot db__dot--s"></i> single dataset <i class="db__dot"></i> six mixed</p>`;
  })();

  /* ---------- 5. Inference interventions: mAP lost ---------- */
  (function interventions() {
    const host = $('#chart-interventions');
    if (!host) return;
    const max = 25;
    host.innerHTML = `<div class="iv">${D.interventions.map((r) => `
      <div class="iv__row">
        <span class="iv__name">${r.name}</span>
        <span class="iv__track"><span class="iv__bar" style="width:${(-r.delta / max) * 100}%"></span></span>
        <span class="iv__val">\u2212${fmt(-r.delta)} <small>mAP</small></span>
      </div>`).join('')}</div>`;
  })();

  /* ---------- 6. Ablation steps ---------- */
  (function ablation() {
    const host = $('#ablation');
    if (!host) return;
    const base = D.ablation[0];
    host.innerHTML = D.ablation.map((r, i) => `
      <div class="ab${r.ours ? ' ab--ours' : ''}">
        <p class="ab__name">${r.name}<span>${r.sub}</span></p>
        <p class="ab__ap">${fmt(r.ap)}<small>AP</small></p>
        <p class="ab__delta">${i ? `+${fmt(r.ap - base.ap)} AP · +${fmt(r.ap75 - base.ap75)} AP<sub>75</sub>` : `AP<sub>75</sub> ${fmt(r.ap75)}`}</p>
      </div>`).join('');
  })();

  /* ---------- 7. Main results table ---------- */
  (function mainTable() {
    const host = $('#table-main');
    if (!host) return;
    const T = D.main;
    const best = T.columns.map((_, j) => Math.max(...T.rows.map((r) => r.values[j])));
    const heads = T.columns.map((c, j) =>
      `<th class="${j === 2 ? 'sep' : ''}">${c.replace(/^AP(\d+)$/, 'AP<sub>$1</sub>')}</th>`).join('');
    const rows = T.rows.map((r) => `<tr class="${r.ours ? 'ours' : ''}"><th scope="row">${r.name}</th>${r.values.map((v, j) =>
      `<td class="${v === best[j] ? 'best' : ''} ${j === 2 ? 'sep' : ''}">${fmt(v)}</td>`).join('')}</tr>`).join('');
    const gain = `<tr class="gain"><th scope="row">Δ vs. LingBot</th>${T.gain.map((v, j) =>
      `<td class="${j === 2 ? 'sep' : ''}">+${fmt(v)}</td>`).join('')}</tr>`;
    host.innerHTML = `<thead><tr><th>Detector</th>${heads}</tr></thead><tbody>${rows}${gain}</tbody>`;
  })();

  /* ---------- 8. Astra table ---------- */
  (function astra() {
    const host = $('#table-astra');
    if (!host) return;
    host.innerHTML = `<thead><tr><th>Setting</th><th>AP</th><th>AP<sub>50</sub></th><th>AP<sub>75</sub></th></tr></thead><tbody>${
      D.astra.map((r) => `<tr class="${r.ours ? 'ours' : ''}"><th scope="row">${r.name}</th><td>${fmt(r.ap)}</td><td>${fmt(r.ap50)}</td><td>${fmt(r.ap75)}</td></tr>`).join('')
    }</tbody>`;
  })();
})();
