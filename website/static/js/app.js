/* Fitting Room - front-end behaviour (no frameworks) */
(() => {
  const $ = (s, root = document) => root.querySelector(s);
  const $$ = (s, root = document) => [...root.querySelectorAll(s)];
  const CSRF = $('meta[name="csrf-token"]').content;
  const page = document.body.dataset.page;
  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  async function api(url, body) {
    const isForm = body instanceof FormData;
    const res = await fetch(url, {
      method: 'POST',
      headers: isForm ? { 'X-CSRF-Token': CSRF } : { 'Content-Type': 'application/json', 'X-CSRF-Token': CSRF },
      body: isForm ? body : JSON.stringify(body || {}),
    });
    let data = {};
    try { data = await res.json(); } catch (_) { /* non-JSON */ }
    if (res.status === 401 && data.login) {
      location.href = data.login + '?next=' + encodeURIComponent(location.pathname + location.search);
      throw new Error('login');
    }
    if (!res.ok) throw new Error(data.error || 'Something went wrong. Please try again.');
    return data;
  }

  function toast(msg, kind = 'info') {
    const box = $('.flashes');
    const el = document.createElement('div');
    el.className = `flash flash-${kind}`;
    el.innerHTML = `<span>${esc(msg)}</span><button class="flash-close" aria-label="Dismiss">×</button>`;
    el.querySelector('button').onclick = () => el.remove();
    box.appendChild(el);
    el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    setTimeout(() => el.remove(), 6000);
  }

  /* ---------- nav & small helpers ---------- */
  const navBtn = $('[data-nav-toggle]');
  if (navBtn) navBtn.addEventListener('click', () => {
    const open = $('[data-nav]').classList.toggle('open');
    navBtn.setAttribute('aria-expanded', open);
  });
  $$('[data-pw-toggle]').forEach((b) => b.addEventListener('click', () => {
    const inp = b.previousElementSibling;
    inp.type = inp.type === 'password' ? 'text' : 'password';
    b.textContent = inp.type === 'password' ? 'Show' : 'Hide';
  }));

  /* ---------- outfit selection (top + bottom, or a dress) ---------- */
  const cap = (s) => s[0].toUpperCase() + s.slice(1);
  const slotsFor = (sel) => (sel.dress ? ['dress'] : ['top', 'bottom']);
  let selection = JSON.parse($('#selection-data').textContent);
  let onSelectionChange = () => {};

  function renderTray(sel) {
    selection = sel;
    const tray = $('[data-tray]');
    if (tray) {
      $('[data-tray-slots]', tray).innerHTML = slotsFor(sel).map((slot) => {
        const g = sel[slot];
        return g
          ? `<div class="tray-slot filled"><img src="${esc(g.image)}" alt=""><span class="tray-name">${esc(g.name)}</span>
             <button class="tray-x" data-clear="${slot}" aria-label="Remove ${esc(g.name)}">×</button></div>`
          : `<div class="tray-slot"><span class="tray-empty">+ ${cap(slot)}</span></div>`;
      }).join('');
      tray.classList.toggle('tray-show', !!(sel.top || sel.bottom || sel.dress));
    }
    $$('.g-card').forEach((c) => {
      const g = sel[c.dataset.cat];
      c.classList.toggle('selected', !!g && String(g.id) === c.dataset.id);
    });
    onSelectionChange(sel);
  }

  document.addEventListener('click', async (e) => {
    const btn = e.target.closest('[data-clear]');
    if (!btn) return;
    e.preventDefault();
    try {
      renderTray(await api('/api/select', { clear: btn.dataset.clear }));
    } catch (err) { if (err.message !== 'login') toast(err.message, 'error'); }
  });

  /* ---------- catalogue ---------- */
  if (page === 'catalogue') {
    const filters = $('[data-filters]');
    const cards = $$('.g-card');
    const typeSel = $('[data-type]');
    const state = {
      cat: new URLSearchParams(location.search).get('cat') || 'all',
      forWho: filters.dataset.defaultFor || 'all',
      type: '', color: '', q: '', favs: false,
    };

    function fillTypes() {
      const seen = new Map();
      cards.forEach((c) => {
        if (state.cat === 'all' || c.dataset.cat === state.cat) seen.set(c.dataset.type, c.dataset.typeLabel);
      });
      const cur = state.type;
      typeSel.innerHTML = '<option value="">All types</option>' +
        [...seen].map(([v, l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join('');
      state.type = seen.has(cur) ? cur : '';
      typeSel.value = state.type;
    }

    function apply() {
      let n = 0;
      cards.forEach((c) => {
        const ok = (state.cat === 'all' || c.dataset.cat === state.cat)
          && (state.forWho === 'all' || c.dataset.gender === state.forWho || c.dataset.gender === 'unisex')
          && (!state.type || c.dataset.type === state.type)
          && (!state.color || c.dataset.color === state.color)
          && (!state.favs || c.dataset.fav === '1')
          && (!state.q || state.q.split(/\s+/).every((w) => c.dataset.search.includes(w)));
        c.hidden = !ok;
        if (ok) n++;
      });
      $('[data-count]').textContent = `${n} item${n === 1 ? '' : 's'}`;
      $('[data-empty]').hidden = n > 0;
      $$('.tab', filters).forEach((t) => t.classList.toggle('active', t.dataset.cat === state.cat));
      $$('[data-for]', filters).forEach((t) => t.classList.toggle('active', t.dataset.for === state.forWho));
      $$('.swatch', filters).forEach((s) => s.setAttribute('aria-pressed', s.dataset.color === state.color));
    }

    $$('.tab', filters).forEach((t) => t.addEventListener('click', () => { state.cat = t.dataset.cat; fillTypes(); apply(); }));
    $$('[data-for]', filters).forEach((t) => t.addEventListener('click', () => { state.forWho = t.dataset.for; apply(); }));
    typeSel.addEventListener('change', () => { state.type = typeSel.value; apply(); });
    $$('.swatch', filters).forEach((s) => s.addEventListener('click', () => {
      state.color = state.color === s.dataset.color ? '' : s.dataset.color; apply();
    }));
    let t;
    $('[data-search]').addEventListener('input', (e) => {
      clearTimeout(t);
      t = setTimeout(() => { state.q = e.target.value.trim().toLowerCase(); apply(); }, 120);
    });
    const favBox = $('[data-favs]');
    if (favBox) favBox.addEventListener('change', () => { state.favs = favBox.checked; apply(); });
    $('[data-reset]').addEventListener('click', () => {
      Object.assign(state, { cat: 'all', forWho: 'all', type: '', color: '', q: '', favs: false });
      $('[data-search]').value = '';
      if (favBox) favBox.checked = false;
      fillTypes(); apply();
    });

    // if the URL targets a garment (#g12), make sure it's visible
    const target = location.hash && $(location.hash);
    if (target && target.classList.contains('g-card')) { state.forWho = 'all'; state.cat = 'all'; }

    fillTypes(); apply();
    if (target) setTimeout(() => target.scrollIntoView({ behavior: 'smooth', block: 'center' }), 100);

    $('[data-grid]').addEventListener('click', async (e) => {
      const card = e.target.closest('.g-card');
      if (!card) return;
      if (e.target.closest('[data-select]')) {
        const hadDress = !!selection.dress, hadSeparates = !!(selection.top || selection.bottom);
        try {
          const sel = await api('/api/select', { garment_id: +card.dataset.id });
          renderTray(sel);
          const cat = card.dataset.cat;
          if (cat === 'dress' && sel.dress && hadSeparates) toast('A dress replaces your top and bottom.', 'info');
          if (cat !== 'dress' && sel[cat] && hadDress) toast('Your dress was swapped for separates.', 'info');
        } catch (err) { toast(err.message, 'error'); }
      } else if (e.target.closest('[data-fav-btn]')) {
        if (filters.dataset.loggedIn !== '1') { toast('Log in to save favourites.', 'info'); return; }
        const b = e.target.closest('[data-fav-btn]');
        try {
          const r = await api('/api/favorite', { garment_id: +card.dataset.id });
          b.classList.toggle('on', r.favorite);
          b.setAttribute('aria-pressed', r.favorite);
          card.dataset.fav = r.favorite ? '1' : '0';
          if (state.favs) apply();
        } catch (err) { if (err.message !== 'login') toast(err.message, 'error'); }
      }
    });
  }

  /* ---------- profile ---------- */
  if (page === 'profile') {
    const cmIn = $('input[name="height_cm"]');
    const kgIn = $('input[name="weight_kg"]');
    const ftIn = $('[data-ft]'), inIn = $('[data-in]'), lbIn = $('[data-lb]');

    function syncFromMetric(unit) {
      if (unit === 'ft' && cmIn.value) {
        const totalIn = +cmIn.value / 2.54;
        ftIn.value = Math.floor(totalIn / 12);
        inIn.value = Math.round((totalIn % 12) * 2) / 2;
      }
      if (unit === 'lb' && kgIn.value) lbIn.value = Math.round(+kgIn.value * 2.20462 * 2) / 2;
    }
    $$('[data-unit-group]').forEach((grp) => {
      $$('[data-unit]', grp).forEach((b) => b.addEventListener('click', () => {
        $$('[data-unit]', grp).forEach((x) => x.classList.toggle('active', x === b));
        $$('[data-pane]', grp).forEach((p) => { p.hidden = p.dataset.pane !== b.dataset.unit; });
        syncFromMetric(b.dataset.unit);
      }));
    });
    const toCm = () => {
      const ft = +ftIn.value || 0, inch = +inIn.value || 0;
      if (ft || inch) cmIn.value = ((ft * 12 + inch) * 2.54).toFixed(1);
    };
    ftIn.addEventListener('input', toCm);
    inIn.addEventListener('input', toCm);
    lbIn.addEventListener('input', () => { if (lbIn.value) kgIn.value = (+lbIn.value / 2.20462).toFixed(1); });

    const photoIn = $('[data-photo-input]');
    if (photoIn) photoIn.addEventListener('change', () => {
      const f = photoIn.files[0];
      if (!f) return;
      $('[data-photo-preview]').innerHTML = `<img src="${URL.createObjectURL(f)}" alt="New photo preview">`;
    });
  }

  /* ---------- try-on studio ---------- */
  if (page === 'studio') {
    const root = $('[data-studio]');
    const dz = $('[data-dropzone]');
    const fileIn = $('[data-person-input]');
    const preview = $('[data-person-preview]');
    const empty = $('.dz-empty', dz);
    const changeBtn = $('[data-dz-change]');
    const saveWrap = $('[data-save-wrap]');
    const genBtn = $('[data-generate]');
    const hint = $('[data-cta-hint]');
    const result = $('[data-result]');
    const hasSaved = root.dataset.hasProfilePhoto === '1';
    let source = hasSaved ? 'saved' : 'new';
    let file = null;
    let busy = false;

    function showPreview(src) {
      if (src) { preview.src = src; preview.hidden = false; empty.hidden = true; dz.classList.add('has-image'); changeBtn.hidden = false; }
      else { preview.hidden = true; preview.removeAttribute('src'); empty.hidden = false; dz.classList.remove('has-image'); changeBtn.hidden = true; }
    }
    if (hasSaved) changeBtn.hidden = false;

    $$('[data-src]').forEach((b) => b.addEventListener('click', () => {
      source = b.dataset.src;
      $$('[data-src]').forEach((x) => x.classList.toggle('active', x === b));
      if (source === 'saved') { showPreview(root.dataset.profilePhoto); saveWrap.hidden = true; }
      else { showPreview(file ? URL.createObjectURL(file) : null); saveWrap.hidden = !file; if (!file) fileIn.click(); }
      update();
    }));

    function takeFile(f) {
      if (!f) return;
      if (!/^image\/(png|jpeg|webp)$/.test(f.type)) { toast('Please choose a JPG, PNG or WEBP image.', 'error'); return; }
      if (f.size > 12 * 1024 * 1024) { toast('That image is too large (max 12 MB).', 'error'); return; }
      file = f; source = 'new';
      $$('[data-src]').forEach((x) => x.classList.toggle('active', x.dataset.src === 'new'));
      showPreview(URL.createObjectURL(f));
      saveWrap.hidden = false;
      update();
    }
    fileIn.addEventListener('change', () => takeFile(fileIn.files[0]));
    dz.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fileIn.click(); } });
    changeBtn.addEventListener('click', (e) => { e.preventDefault(); e.stopPropagation(); fileIn.click(); });
    ['dragenter', 'dragover'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add('drag'); }));
    ['dragleave', 'drop'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove('drag'); }));
    dz.addEventListener('drop', (e) => takeFile(e.dataTransfer.files[0]));

    const hasPhoto = () => (source === 'saved' && hasSaved) || (source === 'new' && !!file);
    const garmentCount = () => $$('.outfit-slot.filled').length;

    function update() {
      const p = hasPhoto(), g = garmentCount();
      genBtn.disabled = busy || !p || !g;
      hint.textContent = busy ? '' : !p && !g ? 'Add your photo and pick a garment to continue.'
        : !p ? 'Add your photo to continue.' : !g ? 'Pick at least one garment to continue.' : 'Ready when you are!';
    }

    const outfit = $('[data-outfit]');
    function renderOutfit(sel) {
      outfit.innerHTML = slotsFor(sel).map((slot) => {
        const g = sel[slot];
        if (!g) {
          return `<div class="outfit-slot"><a class="os-empty" href="/catalogue?cat=${slot}"><span class="os-plus">+</span>
            <span><strong>Add a ${slot}</strong><small class="muted">Choose from the catalogue</small></span></a></div>`;
        }
        const def = outfit.dataset['default' + cap(slot)];
        const opts = g.sizes.map((s) => `<option ${s === def ? 'selected' : ''}>${esc(s)}</option>`).join('');
        return `<div class="outfit-slot filled">
          <div class="os-img"><img src="${esc(g.image)}" alt=""></div>
          <div class="os-body">
            <span class="os-label">${cap(slot)}</span>
            <strong>${esc(g.name)}</strong>
            <span class="muted small">${esc(g.color)} · ${esc(g.type_label)}</span>
            ${opts ? `<label class="os-size">Size <select data-size="${slot}">${opts}</select></label>` : ''}
          </div>
          <div class="os-actions">
            <a class="link small" href="/catalogue?cat=${slot}">Change</a>
            <button class="link small link-muted" data-clear="${slot}">Remove</button>
          </div></div>`;
      }).join('');
      $('[data-outfit-note]').textContent = sel.dress
        ? 'Want separates instead? Remove the dress, or pick a top or bottom in the catalogue.'
        : 'Try a top, a bottom, both together, or pick a dress instead.';
      update();
    }
    onSelectionChange = renderOutfit;

    const setState = (s) => { result.dataset.state = s; };
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));

    async function animateLoading() {
      const steps = ['Preparing your photo…', 'Finding your pose…', 'Fitting the garments…', 'Adding the finishing touches…'];
      const bar = $('[data-progress]');
      for (let i = 0; i < steps.length; i++) {
        $('[data-loading-text]').textContent = steps[i];
        bar.style.width = `${((i + 1) / steps.length) * 90}%`;
        await wait(650);
      }
    }

    genBtn.addEventListener('click', async () => {
      if (genBtn.disabled) return;
      busy = true; update();
      $('[data-see-looks]').hidden = true;
      setState('loading');
      $('[data-progress]').style.width = '0';
      result.scrollIntoView({ behavior: 'smooth', block: 'center' });

      const fd = new FormData();
      if (source === 'new' && file) {
        fd.append('photo', file);
        if ($('[data-save-profile]').checked) fd.append('save_to_profile', '1');
      } else {
        fd.append('use_profile_photo', '1');
      }
      $$('[data-size]').forEach((s) => fd.append(`${s.dataset.size}_size`, s.value));

      try {
        const [r] = await Promise.all([api('/api/tryon', fd), animateLoading()]);
        $('[data-progress]').style.width = '100%';
        if (r.status === 'done' && r.result_url) {
          $('[data-r-result]').src = r.result_url;
          $('[data-r-before]').src = r.person_url;
          $('[data-download]').href = r.result_url;
          setState('done');
        } else if (r.status === 'awaiting_model') {
          $('[data-r-person]').src = r.person_url;
              $('[data-r-garments]').innerHTML = $$('.outfit-slot.filled .os-img img').map((i) => `<img src="${esc(i.src)}" alt="">`).join('');
          setState('awaiting');
        } else {
          $('[data-r-error]').textContent = r.message || 'Please try again.';
          setState('error');
        }
        $('[data-see-looks]').hidden = false;
      } catch (err) {
        if (err.message === 'login') return;
        $('[data-r-error]').textContent = err.message;
        setState('error');
      } finally {
        busy = false; update();
      }
    });

    $$('[data-view]').forEach((b) => b.addEventListener('click', () => {
      $$('[data-view]').forEach((x) => x.classList.toggle('active', x === b));
      $('[data-r-result]').hidden = b.dataset.view !== 'after';
      $('[data-r-before]').hidden = b.dataset.view !== 'before';
    }));

    update();
  }

  /* ---------- admin ---------- */
  if (page === 'admin') {
    const cat = $('[data-admin-cat]');
    const sync = () => $$('[data-sizes]').forEach((box) => {
      const on = box.dataset.sizes === cat.value;
      box.hidden = !on;
      $$('input', box).forEach((i) => { i.disabled = !on; });
    });
    cat.addEventListener('change', sync);
    sync();
  }

  renderTray(selection);   // draws the outfit tray / studio outfit from the saved selection
})();
