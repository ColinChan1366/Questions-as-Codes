(function () {
  // 1. Sync initial theme toggle aria-pressed
  const themeBtn = document.getElementById('theme-toggle');
  if (themeBtn) {
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';
    themeBtn.setAttribute('aria-pressed', isDark ? 'true' : 'false');
  }

  // 2. Scroll Progress Bar + Scroll Spy
  const progressBar = document.getElementById('scroll-progress');
  const navLinks = Array.from(document.querySelectorAll('.nav-links a[href^="#"]'));
  const navSections = navLinks
    .map(function (a) { return document.querySelector(a.getAttribute('href')); })
    .filter(Boolean);

  function onScroll() {
    const scrollTop = window.scrollY || document.documentElement.scrollTop;
    const docH = document.documentElement.scrollHeight - window.innerHeight;
    if (progressBar && docH > 0) {
      progressBar.style.width = Math.min(100, Math.max(0, (scrollTop / docH) * 100)) + '%';
    }
    let activeId = '';
    navSections.forEach(function (sec) {
      if (sec.getBoundingClientRect().top <= 140) activeId = '#' + sec.id;
    });
    navLinks.forEach(function (a) {
      a.classList.toggle('active', a.getAttribute('href') === activeId);
    });
  }
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  // 3. Scroll Reveal Choreography
  const revealEls = document.querySelectorAll('[data-reveal]');
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add('revealed');
          io.unobserve(entry.target);
        }
      });
    }, { threshold: 0.08, rootMargin: '0px 0px -30px 0px' });
    revealEls.forEach(function (el) { io.observe(el); });
  } else {
    revealEls.forEach(function (el) { el.classList.add('revealed'); });
  }

  // 4. Bento Card Cursor Spotlight
  document.querySelectorAll('.bento-card').forEach(function (card) {
    card.addEventListener('mousemove', function (e) {
      const r = card.getBoundingClientRect();
      card.style.setProperty('--mx', (e.clientX - r.left) + 'px');
      card.style.setProperty('--my', (e.clientY - r.top) + 'px');
    });
  });

  // 5. Subtle Interactive Geometric Codebook Canvas behind Hero
  const canvas = document.getElementById('hero-canvas');
  const reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (canvas && !reduceMotion) {
    const ctx = canvas.getContext('2d');
    let cw = 0, ch = 0, dpr = Math.min(window.devicePixelRatio || 1, 2);
    const nodes = [];
    const mouse = { x: -9999, y: -9999 };

    function resize() {
      const rect = canvas.parentElement.getBoundingClientRect();
      cw = rect.width;
      ch = rect.height;
      canvas.width = cw * dpr;
      canvas.height = ch * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function initNodes() {
      nodes.length = 0;
      const count = Math.min(38, Math.max(18, Math.floor(cw / 38)));
      for (let i = 0; i < count; i++) {
        nodes.push({
          x: Math.random() * cw,
          y: Math.random() * ch * 0.72,
          vx: (Math.random() - 0.5) * 0.32,
          vy: (Math.random() - 0.5) * 0.24,
          r: 1.8 + Math.random() * 2.1,
          kind: i % 5 === 0 ? 'warm' : (i % 3 === 0 ? 'cyan' : 'blue')
        });
      }
    }

    window.addEventListener('resize', function () { resize(); initNodes(); });
    window.addEventListener('mousemove', function (e) {
      const rect = canvas.getBoundingClientRect();
      mouse.x = e.clientX - rect.left;
      mouse.y = e.clientY - rect.top;
    }, { passive: true });

    resize();
    initNodes();

    function tick() {
      ctx.clearRect(0, 0, cw, ch);
      const isDark = document.documentElement.getAttribute('data-theme') !== 'light';
      const lineAlpha = isDark ? 0.14 : 0.11;
      const colors = {
        blue: isDark ? 'rgba(96,165,250,0.62)' : 'rgba(29,78,216,0.42)',
        cyan: isDark ? 'rgba(34,211,238,0.62)' : 'rgba(8,145,178,0.42)',
        warm: isDark ? 'rgba(251,146,60,0.72)' : 'rgba(234,88,12,0.5)'
      };

      for (let i = 0; i < nodes.length; i++) {
        const n = nodes[i];
        n.x += n.vx;
        n.y += n.vy;
        if (n.x < 0 || n.x > cw) n.vx *= -1;
        if (n.y < 0 || n.y > ch * 0.75) n.vy *= -1;

        for (let j = i + 1; j < nodes.length; j++) {
          const m = nodes[j];
          const dx = n.x - m.x, dy = n.y - m.y;
          const dist = Math.hypot(dx, dy);
          if (dist < 145) {
            ctx.beginPath();
            ctx.moveTo(n.x, n.y);
            ctx.lineTo(m.x, m.y);
            ctx.strokeStyle = isDark
              ? 'rgba(148,163,184,' + ((1 - dist / 145) * lineAlpha).toFixed(3) + ')'
              : 'rgba(15,23,42,' + ((1 - dist / 145) * lineAlpha).toFixed(3) + ')';
            ctx.lineWidth = 1;
            ctx.stroke();
          }
        }

        const md = Math.hypot(n.x - mouse.x, n.y - mouse.y);
        if (md < 170) {
          ctx.beginPath();
          ctx.moveTo(n.x, n.y);
          ctx.lineTo(mouse.x, mouse.y);
          ctx.strokeStyle = 'rgba(249,115,22,' + ((1 - md / 170) * 0.25).toFixed(3) + ')';
          ctx.lineWidth = 1.1;
          ctx.stroke();
        }

        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fillStyle = colors[n.kind];
        ctx.fill();
      }
      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  // 6. Video Chapters & Live Timecode Sync
  const qcvVideo = document.getElementById('qcv-video');
  const timecodeEl = document.getElementById('video-timecode');
  const chapterBtns = Array.from(document.querySelectorAll('.chapter-btn[data-seek]'));

  function fmtTime(s) {
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    return m + ':' + (sec < 10 ? '0' : '') + sec;
  }

  if (qcvVideo) {
    const soundBtn = document.getElementById('sound-toggle');
    const soundLbl = document.getElementById('sound-lbl');

    function syncSoundUI() {
      if (!soundBtn || !soundLbl) return;
      const isOn = !qcvVideo.muted;
      soundBtn.classList.toggle('unmuted', isOn);
      soundBtn.setAttribute('aria-pressed', isOn ? 'true' : 'false');
      soundLbl.textContent = isOn ? 'Voiceover On' : 'Unmute Voiceover';
    }

    let userSeeked = false;

    if (soundBtn) {
      soundBtn.addEventListener('click', function () {
        const wasMuted = qcvVideo.muted;
        qcvVideo.muted = !wasMuted;
        if (wasMuted) {
          // If visitor unmutes midway through muted autoplay (without manual chapter seek), restart cleanly from 0:00
          if (!userSeeked && qcvVideo.currentTime > 3) qcvVideo.currentTime = 0;
          qcvVideo.volume = 0.9;
          qcvVideo.play().catch(function () {});
        }
        syncSoundUI();
      });
      qcvVideo.addEventListener('volumechange', syncSoundUI);
      syncSoundUI();
    }

    chapterBtns.forEach(function (btn) {
      btn.addEventListener('click', function () {
        userSeeked = true;
        const sec = parseFloat(btn.getAttribute('data-seek')) || 0;
        qcvVideo.currentTime = sec;
        qcvVideo.play().catch(function () {});
      });
    });

    qcvVideo.addEventListener('timeupdate', function () {
      const cur = qcvVideo.currentTime || 0;
      const dur = Number.isFinite(qcvVideo.duration) ? qcvVideo.duration : 68;
      if (timecodeEl) timecodeEl.textContent = fmtTime(cur) + ' / ' + fmtTime(dur);
      chapterBtns.forEach(function (btn) {
        const s = parseFloat(btn.getAttribute('data-seek')) || 0;
        const e = parseFloat(btn.getAttribute('data-end')) || 999;
        btn.classList.toggle('active', cur >= s && cur < e);
      });
    });
  }

  // 7. Experiment Tabs
  const tabBtns = document.querySelectorAll('.tab-btn');
  const tabPanels = document.querySelectorAll('.tab-panel');
  tabBtns.forEach(function (btn) {
    btn.addEventListener('click', function () {
      const target = btn.getAttribute('data-tab');
      tabBtns.forEach(function (b) { b.classList.remove('active'); });
      tabPanels.forEach(function (p) { p.classList.remove('active'); });
      btn.classList.add('active');
      const el = document.getElementById(target);
      if (el) el.classList.add('active');
    });
  });

  // 8. Copy BibTeX
  const copyBtn = document.getElementById('copy-bib');
  const bibCode = document.getElementById('bibtex-code');
  if (copyBtn && bibCode) {
    copyBtn.addEventListener('click', function () {
      const text = bibCode.textContent.trim();
      const markCopied = function () {
        copyBtn.textContent = 'Copied!';
        copyBtn.classList.add('copied');
        setTimeout(function () {
          copyBtn.textContent = 'Copy BibTeX';
          copyBtn.classList.remove('copied');
        }, 2000);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(markCopied).catch(markCopied);
      } else {
        const ta = document.createElement('textarea');
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand('copy'); } catch (e) {}
        document.body.removeChild(ta);
        markCopied();
      }
    });
  }

  // 9. Image Lightbox Zoom
  const lightbox = document.getElementById('lightbox');
  const lightboxImg = document.getElementById('lightbox-img');
  if (lightbox && lightboxImg) {
    document.querySelectorAll('img[data-zoom]').forEach(function (img) {
      img.addEventListener('click', function () {
        lightboxImg.src = img.src;
        lightboxImg.alt = img.alt;
        lightbox.classList.add('open');
      });
    });
    lightbox.addEventListener('click', function () { lightbox.classList.remove('open'); });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') lightbox.classList.remove('open');
    });
  }

  // 10. Interactive 2D Whitened Answer Space Lab (Figure 3 counting-difference example)
  const btnSC = document.getElementById('btn-mode-sc');
  const btnQCV = document.getElementById('btn-mode-qcv');
  const presetBtns = document.querySelectorAll('.preset-btn[data-preset]');
  const sliderBias = document.getElementById('slider-bias');
  const sliderAux = document.getElementById('slider-aux');
  const sliderBudget = document.getElementById('slider-budget');

  const valBias = document.getElementById('val-bias');
  const valAux = document.getElementById('val-aux');
  const valBudget = document.getElementById('val-budget');
  const leftTitle = document.getElementById('left-pane-title');
  const rightTitle = document.getElementById('right-pane-title');
  const rightTag = document.getElementById('right-tag');
  const scoreHdr = document.getElementById('score-col-hdr');
  const distContainer = document.getElementById('sim-distributions');
  const codeRows = document.getElementById('sim-codebook-rows');
  const verdictBox = document.getElementById('sim-verdict');
  const projSvg = document.getElementById('proj-svg');

  const statRho = document.getElementById('stat-rho');
  const statBeff = document.getElementById('stat-beff');
  const statKappa = document.getElementById('stat-kappa');
  const statYhat = document.getElementById('stat-yhat');

  let mode = 'qcv';

  function renderBars(title, roleTag, items, colorClass) {
    let html = '<div class="dist-block"><div class="dist-title"><span>' + title + '</span><span class="role-tag">' + roleTag + '</span></div>';
    items.forEach(function (it) {
      const pct = Math.round(it.p * 100);
      html += '<div class="bar-row">' +
        '<span class="ans-lbl">' + it.label + '</span>' +
        '<div class="bar-track"><div class="bar-fill ' + colorClass + '" style="width:' + pct + '%"></div></div>' +
        '<span class="pct">' + pct + '%</span>' +
        '</div>';
    });
    html += '</div>';
    return html;
  }

  function renderProjectionSVG(opts) {
    if (!projSvg) return;
    // Coordinate layout for 540x235 whitened answer space
    const truePt = { x: 312, y: 118 };   // (d=3, b=5, m=2)
    const d2PtA  = { x: 116, y: 122 };   // (d=2, b=4, m=2)
    const d2PtB  = { x: 152, y: 184 };   // (d=2, b=5, m=3)
    const d4Pt   = { x: 458, y: 126 };   // (d=4, b=5, m=1)
    const infPt  = { x: 214, y: 92 };    // (d=2, b=5, m=2) infeasible

    // Margin circle radius scales subtly with budget B (larger d_tar)
    const marginR = 72 + (opts.B - 3) * 4.5;

    // Position observation z based on normalized kappa (distance from truePt toward d2PtA)
    // When kappa = 1, distance == marginR
    let zDist = Math.min(188, opts.kappa * marginR);
    if (opts.mode === 'sc') {
      // In SC mode, no auxiliary constraints: z sits near d=2 axis
      zDist = 138 + (opts.pWrongTarget - 0.5) * 90;
    }
    const angle = Math.PI + 0.14 * (opts.pWrongTarget - 0.55); // toward left (d=2)
    const zx = Math.max(46, Math.min(490, truePt.x + Math.cos(angle) * zDist));
    const zy = Math.max(48, Math.min(200, truePt.y + Math.sin(angle) * zDist - 14));

    const targetPt = (opts.bestD === 3) ? truePt : (opts.bestD === 2 ? d2PtA : d4Pt);
    const rayCol = (opts.bestD === 3) ? 'var(--teal-bright)' : 'var(--danger)';

    let svg = '' +
      '<defs>' +
      '  <radialGradient id="safeZone" cx="50%" cy="50%" r="50%">' +
      '    <stop offset="0%" stop-color="#14b8a6" stop-opacity="0.24" />' +
      '    <stop offset="100%" stop-color="#14b8a6" stop-opacity="0.03" />' +
      '  </radialGradient>' +
      '  <marker id="arrowHead" markerWidth="8" markerHeight="8" refX="6" refY="4" orient="auto">' +
      '    <path d="M0,1 L7,4 L0,7 Z" fill="' + (opts.bestD === 3 ? '#0f766e' : '#dc2626') + '" />' +
      '  </marker>' +
      '</defs>';

    // Subtle grid lines
    for (let x = 45; x < 540; x += 55) {
      svg += '<line x1="' + x + '" y1="0" x2="' + x + '" y2="235" stroke="currentColor" stroke-opacity="0.07" />';
    }
    for (let y = 38; y < 235; y += 48) {
      svg += '<line x1="0" y1="' + y + '" x2="540" y2="' + y + '" stroke="currentColor" stroke-opacity="0.07" />';
    }

    // Legend top bar
    svg += '<g font-size="10.5" font-family="JetBrains Mono, monospace" fill="currentColor" opacity="0.86">' +
      '<circle cx="24" cy="18" r="4.5" fill="#2563eb"/><text x="34" y="22">d=2</text>' +
      '<circle cx="78" cy="18" r="4.5" fill="#ea580c"/><text x="88" y="22">d=3 (truth)</text>' +
      '<circle cx="176" cy="18" r="4.5" fill="#0f766e"/><text x="186" y="22">d=4</text>' +
      '<text x="228" y="22" fill="var(--danger)" font-weight="700">✕ infeasible</text>' +
      (opts.mode === 'qcv' ? '<text x="340" y="22" fill="var(--teal-bright)" font-weight="600">◯ κ=1 safe zone</text>' : '<text x="340" y="22" fill="var(--muted)">No code constraints</text>') +
      '</g>';

    if (opts.mode === 'qcv') {
      // Margin circle (kappa = 1 boundary) around true codeword
      svg += '<circle cx="' + truePt.x + '" cy="' + truePt.y + '" r="' + marginR.toFixed(1) + '" fill="url(#safeZone)" stroke="var(--teal-bright)" stroke-opacity="0.72" stroke-width="1.6" stroke-dasharray="5,4" />';
      svg += '<text x="' + (truePt.x + marginR * 0.62).toFixed(0) + '" y="' + (truePt.y - marginR * 0.72).toFixed(0) + '" font-size="10.5" font-weight="700" font-family="JetBrains Mono, monospace" fill="var(--teal-bright)">κ = 1</text>';

      // Infeasible X markers
      const infeasPts = [infPt, { x: 256, y: 176 }, { x: 386, y: 74 }, { x: 392, y: 186 }];
      infeasPts.forEach(function (pt, idx) {
        svg += '<g stroke="#f87171" stroke-width="2" opacity="' + (idx === 0 ? '0.95' : '0.45') + '">' +
          '<line x1="' + (pt.x - 5) + '" y1="' + (pt.y - 5) + '" x2="' + (pt.x + 5) + '" y2="' + (pt.y + 5) + '"/>' +
          '<line x1="' + (pt.x - 5) + '" y1="' + (pt.y + 5) + '" x2="' + (pt.x + 5) + '" y2="' + (pt.y - 5) + '"/>' +
          '</g>';
      });
      svg += '<text x="' + (infPt.x - 44) + '" y="' + (infPt.y - 12) + '" font-size="10" font-family="JetBrains Mono, monospace" fill="#f87171">(2,5,2) infeasible</text>';
    }

    // Feasible codewords
    svg += '<circle cx="' + d2PtA.x + '" cy="' + d2PtA.y + '" r="7" fill="#3b82f6" />';
    svg += '<text x="' + d2PtA.x + '" y="' + (d2PtA.y + 20) + '" text-anchor="middle" font-size="10" font-family="JetBrains Mono, monospace" fill="#60a5fa">(2,4,2)</text>';

    if (opts.mode === 'qcv') {
      svg += '<circle cx="' + d2PtB.x + '" cy="' + d2PtB.y + '" r="6" fill="#3b82f6" opacity="0.72" />';
      svg += '<text x="' + d2PtB.x + '" y="' + (d2PtB.y + 18) + '" text-anchor="middle" font-size="9.5" font-family="JetBrains Mono, monospace" fill="#60a5fa" opacity="0.8">(2,5,3)</text>';
    }

    svg += '<circle cx="' + d4Pt.x + '" cy="' + d4Pt.y + '" r="7" fill="#14b8a6" />';
    svg += '<text x="' + d4Pt.x + '" y="' + (d4Pt.y + 20) + '" text-anchor="middle" font-size="10" font-family="JetBrains Mono, monospace" fill="#2dd4bf">(4,5,1)</text>';

    // True codeword (3,5,2)
    svg += '<circle cx="' + truePt.x + '" cy="' + truePt.y + '" r="8" fill="#f97316" />';
    svg += '<text x="' + truePt.x + '" y="' + (truePt.y + 22) + '" text-anchor="middle" font-size="10.5" font-weight="700" font-family="JetBrains Mono, monospace" fill="#fb923c">(3,5,2) ★</text>';

    // Projection ray from z -> winner
    const dx = targetPt.x - zx, dy = targetPt.y - zy;
    const len = Math.hypot(dx, dy) || 1;
    const endX = targetPt.x - (dx / len) * 14;
    const endY = targetPt.y - (dy / len) * 14;
    svg += '<line x1="' + zx.toFixed(1) + '" y1="' + zy.toFixed(1) + '" x2="' + endX.toFixed(1) + '" y2="' + endY.toFixed(1) + '" stroke="' + rayCol + '" stroke-width="2.5" marker-end="url(#arrowHead)" />';

    // Highlight halo on winning codeword
    svg += '<circle cx="' + targetPt.x + '" cy="' + targetPt.y + '" r="15" fill="none" stroke="' + rayCol + '" stroke-width="2" opacity="0.9" />';

    // Observation diamond z
    svg += '<polygon points="' + zx + ',' + (zy - 9) + ' ' + (zx + 9) + ',' + zy + ' ' + zx + ',' + (zy + 9) + ' ' + (zx - 9) + ',' + zy + '" fill="#f8fafc" stroke="#0f172a" stroke-width="2" />';
    svg += '<text x="' + zx.toFixed(0) + '" y="' + (zy + 22).toFixed(0) + '" text-anchor="middle" font-size="10.5" font-weight="700" font-family="JetBrains Mono, monospace" fill="currentColor">z (VLM)</text>';

    projSvg.innerHTML = svg;
  }

  function updateSim() {
    if (!sliderBias || !sliderAux || !sliderBudget) return;
    const pWrongTarget = parseInt(sliderBias.value, 10) / 100;
    const pTrueAux = parseInt(sliderAux.value, 10) / 100;
    const B = parseInt(sliderBudget.value, 10);

    valBias.textContent = Math.round(pWrongTarget * 100) + '%';
    valAux.textContent = Math.round(pTrueAux * 100) + '%';
    valBudget.textContent = 'B = ' + B;

    const remT = Math.max(0.02, 1 - pWrongTarget);
    const pT = { 2: pWrongTarget, 3: remT * 0.72, 4: remT * 0.28 };
    const remA = Math.max(0.02, 1 - pTrueAux);
    const pB = { 4: remA * 0.62, 5: pTrueAux, 6: remA * 0.38 };
    const pM = { 1: remA * 0.42, 2: pTrueAux, 3: remA * 0.58 };

    const rhoSC = 0.74;
    const rhoQCV = Math.max(0.03, 0.16 - 0.015 * (B - 3));
    const rho = (mode === 'qcv') ? rhoQCV : rhoSC;
    const beff = B / (1 + (B - 1) * rho);

    if (mode === 'sc') {
      leftTitle.textContent = 'Repeated Target Calls (' + B + '× same q0)';
      rightTitle.textContent = 'Unconstrained Majority Vote Space';
      if (rightTag) rightTag.textContent = 'Self-Consistency';
      scoreHdr.textContent = 'Vote Share';

      const pT2 = Math.min(0.95, pT[2] + 0.03);
      const pT3 = Math.max(0.03, (1 - pT2) * 0.72);
      const pT4 = Math.max(0.02, 1 - pT2 - pT3);

      distContainer.innerHTML =
        renderBars('Call 1: #more bikes than motorcycles?', 'target q0', [
          { label: 'd = 2', p: pT[2] },
          { label: 'd = 3', p: pT[3] },
          { label: 'd = 4', p: pT[4] }
        ], 'gray') +
        renderBars('Calls 2..' + B + ': resampled same q0', 'ρ̄ = ' + rhoSC.toFixed(2), [
          { label: 'd = 2', p: pT2 },
          { label: 'd = 3', p: pT3 },
          { label: 'd = 4', p: pT4 }
        ], 'gray');

      const vote2 = (pT[2] + (B - 1) * pT2) / B;
      const vote3 = (pT[3] + (B - 1) * pT3) / B;
      const vote4 = (pT[4] + (B - 1) * pT4) / B;
      const winner = (vote2 >= vote3 && vote2 >= vote4) ? 2 : (vote3 >= vote4 ? 3 : 4);

      renderProjectionSVG({ mode: 'sc', B: B, kappa: 1.4, pWrongTarget: pWrongTarget, bestD: winner });

      codeRows.innerHTML =
        '<tr class="' + (winner === 2 ? 'wrong-winner' : '') + '"><td>d = 2 (no aux check)</td><td>unchecked</td><td>' + (vote2 * 100).toFixed(1) + '%</td></tr>' +
        '<tr class="' + (winner === 3 ? 'winner' : '') + '"><td>d = 3 (ground truth)</td><td>unchecked</td><td>' + (vote3 * 100).toFixed(1) + '%</td></tr>' +
        '<tr class="' + (winner === 4 ? 'wrong-winner' : '') + '"><td>d = 4 (no aux check)</td><td>unchecked</td><td>' + (vote4 * 100).toFixed(1) + '%</td></tr>';

      statRho.textContent = rhoSC.toFixed(2);
      statBeff.textContent = beff.toFixed(2);
      statKappa.textContent = 'n/a';
      statYhat.textContent = String(winner);

      if (winner === 3) {
        verdictBox.className = 'verdict-banner ok';
        verdictBox.innerHTML = '<strong>Prediction: ŷ₀ = 3 (Correct)</strong><span>Target bias was low enough for majority vote to survive, but error correlation stays high (ρ̄ = 0.74, B<sub>eff</sub> = ' + beff.toFixed(2) + ').</span>';
      } else {
        verdictBox.className = 'verdict-banner fail';
        verdictBox.innerHTML = '<strong>✗ Shared Visual Error Preserved: ŷ₀ = ' + winner + '</strong><span>All ' + B + ' calls ask the exact same target question. Correlated errors (ρ̄ = 0.74) collapse ' + B + ' calls into only <strong>B<sub>eff</sub> = ' + beff.toFixed(2) + '</strong> effective measurements.</span>';
      }
      return;
    }

    // QCV Mode
    leftTitle.textContent = 'Frozen VLM Calibrated Measurements';
    rightTitle.textContent = 'Whitened Answer Space & Mahalanobis Projection';
    if (rightTag) rightTag.textContent = 'Eq. (6)–(8)';
    scoreHdr.textContent = 'Energy E ↓';

    distContainer.innerHTML =
      renderBars('T: #more bikes than motorcycles?', 'target d', [
        { label: 'd = 2', p: pT[2] },
        { label: 'd = 3', p: pT[3] },
        { label: 'd = 4', p: pT[4] }
      ], 'blue') +
      renderBars('A1: How many bicycles are there?', 'aux b', [
        { label: 'b = 4', p: pB[4] },
        { label: 'b = 5', p: pB[5] },
        { label: 'b = 6', p: pB[6] }
      ], 'teal') +
      renderBars('A2: How many motorcycles are there?', 'aux m', [
        { label: 'm = 1', p: pM[1] },
        { label: 'm = 2', p: pM[2] },
        { label: 'm = 3', p: pM[3] }
      ], 'warm');

    const wT = 0.85;
    const wAux = 1.0 + 0.14 * (B - 3);

    function energy(d, b, m) {
      const eT = Math.pow(1 - pT[d], 2) + Object.keys(pT).reduce(function (acc, k) {
        return acc + (Number(k) === d ? 0 : Math.pow(pT[k], 2));
      }, 0);
      const eB = Math.pow(1 - pB[b], 2) + Object.keys(pB).reduce(function (acc, k) {
        return acc + (Number(k) === b ? 0 : Math.pow(pB[k], 2));
      }, 0);
      const eM = Math.pow(1 - pM[m], 2) + Object.keys(pM).reduce(function (acc, k) {
        return acc + (Number(k) === m ? 0 : Math.pow(pM[k], 2));
      }, 0);
      return wT * eT + wAux * (eB + eM);
    }

    const candidates = [
      { d: 3, b: 5, m: 2, feasible: true, label: '(3, 5, 2)' },
      { d: 2, b: 4, m: 2, feasible: true, label: '(2, 4, 2)' },
      { d: 2, b: 5, m: 3, feasible: true, label: '(2, 5, 3)' },
      { d: 4, b: 5, m: 1, feasible: true, label: '(4, 5, 1)' },
      { d: 2, b: 5, m: 2, feasible: false, label: '(2, 5, 2)' }
    ];

    candidates.forEach(function (c) { c.E = energy(c.d, c.b, c.m); });
    const feasibleList = candidates.filter(function (c) { return c.feasible; });
    feasibleList.sort(function (a, b) { return a.E - b.E; });
    const best = feasibleList[0];

    const rTrue = Math.sqrt(energy(3, 5, 2));
    const dTar = Math.sqrt(2 * wT + 2 * wAux);
    const kappa = (2 * rTrue) / dTar;

    renderProjectionSVG({ mode: 'qcv', B: B, kappa: kappa, pWrongTarget: pWrongTarget, bestD: best.d });

    let rowsHtml = '';
    feasibleList.slice(0, 3).forEach(function (c) {
      const isBest = (c === best);
      const cls = isBest ? (c.d === 3 ? 'winner' : 'wrong-winner') : '';
      rowsHtml += '<tr class="' + cls + '">' +
        '<td>' + c.label + (c.d === 3 ? ' ★' : '') + '</td>' +
        '<td>' + c.b + '−' + c.m + '=' + c.d + ' ✓</td>' +
        '<td>' + c.E.toFixed(2) + (isBest ? ' ← min' : '') + '</td>' +
        '</tr>';
    });
    const inf = candidates.find(function (c) { return !c.feasible; });
    rowsHtml += '<tr class="infeasible"><td>' + inf.label + '</td><td>5−2≠2 ✕</td><td>infeasible</td></tr>';
    codeRows.innerHTML = rowsHtml;

    statRho.textContent = rhoQCV.toFixed(2);
    statBeff.textContent = beff.toFixed(2);
    statKappa.textContent = kappa.toFixed(2);
    statYhat.textContent = String(best.d);

    if (best.d === 3) {
      verdictBox.className = 'verdict-banner ok';
      verdictBox.innerHTML =
        '<strong>✓ Corrected to ŷ₀ = 3 (Ground Truth Recovered)</strong>' +
        '<span>Inconsistent tuple (2, 5, 2) is excluded. With κ = ' + kappa.toFixed(2) + (kappa < 1 ? ' < 1 (inside safe margin circle)' : '') + ', Mahalanobis projection leverages complementary probes A₁ &amp; A₂ (B<sub>eff</sub> = ' + beff.toFixed(2) + ') to override the initial error.</span>';
    } else {
      verdictBox.className = 'verdict-banner fail';
      verdictBox.innerHTML =
        '<strong>✕ Boundary Exceeded: ŷ₀ = ' + best.d + ' (κ = ' + kappa.toFixed(2) + ' ≥ 1)</strong>' +
        '<span>Observation z moved outside the Eq. (8) margin circle. Raise auxiliary reliability or increase budget B to expand d<sub>tar</sub> and restore exact recovery.</span>';
    }
  }

  function setMode(next) {
    mode = next;
    if (btnSC && btnQCV) {
      btnSC.classList.toggle('active', next === 'sc');
      btnQCV.classList.toggle('active', next === 'qcv');
    }
    updateSim();
  }

  if (btnSC && btnQCV) {
    btnSC.addEventListener('click', function () {
      presetBtns.forEach(function (b) { b.classList.remove('active'); });
      setMode('sc');
    });
    btnQCV.addEventListener('click', function () {
      presetBtns.forEach(function (b) { b.classList.remove('active'); });
      setMode('qcv');
    });
    [sliderBias, sliderAux, sliderBudget].forEach(function (el) {
      el.addEventListener('input', function () {
        presetBtns.forEach(function (b) { b.classList.remove('active'); });
        updateSim();
      });
    });

    presetBtns.forEach(function (btn) {
      btn.addEventListener('click', function () {
        presetBtns.forEach(function (b) { b.classList.remove('active'); });
        btn.classList.add('active');
        const p = btn.getAttribute('data-preset');
        if (p === 'corrected') {
          sliderBias.value = '68'; sliderAux.value = '82'; sliderBudget.value = '5';
          setMode('qcv');
        } else if (p === 'sc-trap') {
          sliderBias.value = '68'; sliderAux.value = '82'; sliderBudget.value = '5';
          setMode('sc');
        } else if (p === 'boundary') {
          sliderBias.value = '82'; sliderAux.value = '42'; sliderBudget.value = '3';
          setMode('qcv');
        }
      });
    });

    updateSim();
  }
})();
