(() => {
  const $ = selector => document.querySelector(selector);
  const all = selector => Array.from(document.querySelectorAll(selector));

  const theme = $('#theme');
  function applyTheme(mode) {
    document.documentElement.dataset.theme = mode;
    theme.setAttribute('aria-pressed', String(mode === 'dark'));
    theme.title = mode === 'dark' ? 'Use light mode' : 'Use dark mode';
    $('meta[name="theme-color"]').content = mode === 'dark' ? '#080d1c' : '#ffffff';
  }
  applyTheme(document.documentElement.dataset.theme || 'dark');
  theme.hidden = false;
  theme.onclick = () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    applyTheme(next);
    try { localStorage.setItem('qcv-theme', next); } catch {}
  };

  const menu = $('#menu-toggle');
  const nav = $('#nav');
  menu.hidden = false;
  function setMenu(open) {
    menu.setAttribute('aria-expanded', String(open));
    nav.classList.toggle('open', open);
  }
  menu.onclick = () => setMenu(!nav.classList.contains('open'));
  document.addEventListener('click', event => {
    if (!menu.contains(event.target)) setMenu(false);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && nav.classList.contains('open')) {
      setMenu(false);
      menu.focus();
    }
    if (event.key === 'Tab' && event.target === menu && !event.shiftKey && nav.classList.contains('open')) {
      event.preventDefault();
      nav.querySelector('a').focus();
    }
  });
  document.addEventListener('focusin', event => {
    if (!event.target.closest('.topbar')) setMenu(false);
  });

  // Table 1 is the single source for both the chart and CSV export.
  const model = $('#model');
  const baseline = $('#baseline');
  const data = new Map();
  const benchmarks = all('#tab-main thead th').slice(2, 6).map(cell => cell.textContent);
  for (const row of all('#tab-main tbody tr')) {
    const [method, backbone, ...scores] = Array.from(row.cells, cell => cell.textContent);
    const name = backbone.split(' / ')[0];
    if (!data.has(name)) data.set(name, new Map());
    data.get(name).set(method.replace(/ \(.*\)$/, ''), scores);
  }
  for (const name of data.keys()) model.add(new Option(name, name));

  function renderChart() {
    const rows = data.get(model.value);
    const target = rows.get(baseline.value);
    const qcv = rows.get('QCV');
    const gain = (Number(qcv[4]) - Number(target[4])).toFixed(1);
    $('#score').textContent = qcv[4] + '%';
    $('#difference').textContent = '+' + gain + ' pp over ' + baseline.value + ' (' + target[4] + '%)';
    $('#baseline-name').textContent = baseline.value;
    $('#bars').replaceChildren(...benchmarks.map((name, i) => {
      const group = document.createElement('div');
      group.className = 'bar-pair';
      group.setAttribute('role', 'img');
      group.setAttribute('aria-label', name + ', ' + baseline.value + ' ' + target[i] + '%, QCV ' + qcv[i] + '%');
      for (const score of [target[i], qcv[i]]) {
        const bar = document.createElement('div');
        bar.style.height = score + '%';
        const label = document.createElement('span');
        label.textContent = score;
        bar.append(label);
        group.append(bar);
      }
      const label = document.createElement('b');
      label.textContent = name;
      group.append(label);
      return group;
    }));
  }
  function changeModel() {
    const current = baseline.value;
    const methods = Array.from(data.get(model.value).keys()).filter(key => key !== 'QCV');
    baseline.replaceChildren(...methods.map(key => new Option(key, key)));
    if (methods.includes(current)) baseline.value = current;
    baseline.disabled = methods.length < 2;
    renderChart();
  }
  model.onchange = changeModel;
  baseline.onchange = renderChart;
  changeModel();
  $('.comparison').hidden = false;
  $('#tab-main details').open = false;

  // Link to individual result views without losing the section header.
  const tabs = all('.tabs a');
  const results = $('#results');
  const csv = $('#csv');
  $('.tabs').setAttribute('role', 'tablist');
  tabs.forEach((tab, index) => {
    const panel = $(tab.hash);
    tab.setAttribute('role', 'tab');
    tab.id = 'view-' + panel.id;
    tab.setAttribute('aria-controls', panel.id);
    panel.setAttribute('role', 'tabpanel');
    panel.setAttribute('aria-labelledby', tab.id);
    panel.tabIndex = 0;
    tab.onclick = event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      if (location.hash !== tab.hash) history.pushState(null, '', tab.hash);
      showTab(tab);
    };
    tab.onkeydown = event => {
      const keys = { ArrowRight: (index + 1) % tabs.length, ArrowLeft: (index + tabs.length - 1) % tabs.length,
        Home: 0, End: tabs.length - 1, ' ': index };
      if (!(event.key in keys)) return;
      event.preventDefault();
      const next = tabs[keys[event.key]];
      next.focus({ preventScroll: true });
      next.click();
    };
  });

  function showTab(active) {
    for (const tab of tabs) {
      const on = tab === active;
      tab.setAttribute('aria-selected', String(on));
      tab.tabIndex = on ? 0 : -1;
      $(tab.hash).hidden = !on;
    }
    csv.hidden = !$(active.hash).querySelector('table');
  }
  function navigate() {
    const tab = tabs.find(t => t.hash === location.hash);
    if (tab || !location.hash || location.hash === '#results') showTab(tab || tabs[0]);
    if (tab) results.scrollIntoView({ behavior: 'instant' });
    if (location.hash === '#abstract') $('#abstract').open = true;
  }
  window.addEventListener('hashchange', navigate);
  showTab(tabs[0]);
  navigate();
  // The browser performs its own initial fragment scroll after deferred scripts.
  window.addEventListener('load', navigate, { once: true });

  csv.onclick = () => {
    const panel = $('.panel:not([hidden])');
    const quote = cell => '"' + cell.textContent.trim().replaceAll('"', '""') + '"';
    const lines = Array.from(panel.querySelector('table').rows,
      row => Array.from(row.cells, quote).join(','));
    const file = new Blob(['\uFEFF' + lines.join('\r\n') + '\r\n'], { type: 'text/csv;charset=utf-8' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(file);
    link.download = 'qcv-' + panel.id.slice(4) + '.csv';
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };

  const links = all('#nav a');
  let last;
  function track() {
    const bottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
    const active = bottom ? links.at(-1) : links.filter(a => $(a.hash).getBoundingClientRect().top <= 130).at(-1);
    if (last === active) return;
    last?.removeAttribute('aria-current');
    active?.setAttribute('aria-current', 'location');
    last = active;
  }
  window.addEventListener('scroll', track, { passive: true });
  window.addEventListener('resize', track);
  track();

  const video = $('#qcv-video');
  const chapters = all('[data-seek]');
  $('.chapters').hidden = false;
  chapters.forEach(btn => {
    btn.onclick = async () => {
      video.currentTime = Number(btn.dataset.seek);
      try { await video.play(); } catch { video.focus(); }
    };
  });
  video.ontimeupdate = () => {
    const active = chapters.filter(btn => video.currentTime >= Number(btn.dataset.seek)).at(-1);
    for (const btn of chapters) {
      if (btn === active) btn.setAttribute('aria-current', 'true');
      else btn.removeAttribute('aria-current');
    }
  };
  video.ontimeupdate();

  const copy = $('#copy-bib');
  copy.hidden = false;
  let timer;
  copy.onclick = async () => {
    const bibtex = $('#bibtex');
    const status = $('.copy-status');
    clearTimeout(timer);
    try {
      await navigator.clipboard.writeText(bibtex.textContent);
      copy.querySelector('span').textContent = 'Copied';
      status.textContent = 'Citation copied to clipboard.';
      status.classList.add('sr-only');
    } catch {
      const range = document.createRange();
      range.selectNodeContents(bibtex);
      window.getSelection().removeAllRanges();
      window.getSelection().addRange(range);
      status.classList.remove('sr-only');
      status.textContent = 'Automatic copying is unavailable. Copy the selected text or download the .bib file.';
    }
    timer = setTimeout(() => {
      copy.querySelector('span').textContent = 'Copy BibTeX';
      status.textContent = '';
    }, 5500);
  };

  const dialog = $('#lightbox');
  if (dialog.showModal) {
    const frame = $('.zoom-frame');
    const img = frame.querySelector('img');
    const zoom = $('#magnify');
    function magnify(full) {
      frame.classList.toggle('full', full);
      zoom.setAttribute('aria-pressed', String(full));
      frame.scrollTop = frame.scrollLeft = 0;
    }
    all('[data-figure]').forEach(link => {
      link.onclick = event => {
        if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        img.src = link.href;
        img.alt = link.dataset.figure;
        magnify(false);
        dialog.showModal();
      };
    });
    zoom.onclick = img.onclick = () => magnify(!frame.classList.contains('full'));
    $('#dismiss').onclick = () => dialog.close();
    dialog.onclick = event => {
      if (event.target === dialog || event.target === frame) dialog.close();
    };
  }
})();
