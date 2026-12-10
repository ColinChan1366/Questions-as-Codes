(function () {
  // 1. Light / Dark theme toggle
  const themeBtn = document.getElementById('theme-toggle');
  if (themeBtn) {
    themeBtn.addEventListener('click', function () {
      const root = document.documentElement;
      const cur = root.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
      const next = cur === 'dark' ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
      try { localStorage.setItem('qcv-theme', next); } catch (e) {}
    });
  }

  // 1b. Video chapter jump buttons
  const qcvVideo = document.getElementById('qcv-video');
  if (qcvVideo) {
    document.querySelectorAll('.chapter-btn[data-seek]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        const sec = parseFloat(btn.getAttribute('data-seek')) || 0;
        qcvVideo.currentTime = sec;
        qcvVideo.play().catch(function () {});
      });
    });
  }

  // 2. Experiment tabs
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

  // 3. Copy BibTeX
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

  // 4. Image lightbox zoom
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
    lightbox.addEventListener('click', function () {
      lightbox.classList.remove('open');
    });
    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape') lightbox.classList.remove('open');
    });
  }

  // 5. Interactive QCV vs Self-Consistency Simulator (Figure 3 counting-difference example)
  // Ground truth scene: b = 5 bicycles, m = 2 motorcycles => d* = b - m = 3
  const btnSC = document.getElementById('btn-mode-sc');
  const btnQCV = document.getElementById('btn-mode-qcv');
  const sliderBias = document.getElementById('slider-bias');
  const sliderAux = document.getElementById('slider-aux');
  const sliderBudget = document.getElementById('slider-budget');

  const valBias = document.getElementById('val-bias');
  const valAux = document.getElementById('val-aux');
  const valBudget = document.getElementById('val-budget');
  const leftTitle = document.getElementById('left-pane-title');
  const rightTitle = document.getElementById('right-pane-title');
  const scoreHdr = document.getElementById('score-col-hdr');
  const distContainer = document.getElementById('sim-distributions');
  const codeRows = document.getElementById('sim-codebook-rows');
  const verdictBox = document.getElementById('sim-verdict');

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

  function updateSim() {
    if (!sliderBias || !sliderAux || !sliderBudget) return;
    const pWrongTarget = parseInt(sliderBias.value, 10) / 100; // probability VLM puts on wrong d=2
    const pTrueAux = parseInt(sliderAux.value, 10) / 100;      // probability VLM puts on true b=5, m=2
    const B = parseInt(sliderBudget.value, 10);

    valBias.textContent = Math.round(pWrongTarget * 100) + '%';
    valAux.textContent = Math.round(pTrueAux * 100) + '%';
    valBudget.textContent = 'B = ' + B;

    // Target distribution p0 over d in {2, 3, 4}
    const remT = Math.max(0.02, 1 - pWrongTarget);
    const pT = {
      2: pWrongTarget,
      3: remT * 0.72,
      4: remT * 0.28
    };

    // Auxiliary A1 (#bicycles) over {4, 5, 6}, truth b = 5
    const remA = Math.max(0.02, 1 - pTrueAux);
    const pB = {
      4: remA * 0.62,
      5: pTrueAux,
      6: remA * 0.38
    };

    // Auxiliary A2 (#motorcycles) over {1, 2, 3}, truth m = 2
    const pM = {
      1: remA * 0.42,
      2: pTrueAux,
      3: remA * 0.58
    };

    // Empirical correlation profiles from paper (Table 3 & Fig. 5)
    const rhoSC = 0.74;
    const rhoQCV = Math.max(0.03, 0.16 - 0.015 * (B - 3));
    const rho = (mode === 'qcv') ? rhoQCV : rhoSC;
    const beff = B / (1 + (B - 1) * rho);

    if (mode === 'sc') {
      leftTitle.textContent = 'Repeated Target Calls (' + B + 'x same question q0)';
      rightTitle.textContent = 'Majority Vote Aggregation (No Constraint Code)';
      scoreHdr.textContent = 'Vote Share';

      // Show repeated correlated samples
      const pT2 = Math.min(0.95, pT[2] + 0.03);
      const pT3 = Math.max(0.03, (1 - pT2) * 0.72);
      const pT4 = Math.max(0.02, 1 - pT2 - pT3);

      distContainer.innerHTML =
        renderBars('Call 1: #more bikes than motorcycles?', 'q0 (target)', [
          { label: 'd = 2', p: pT[2] },
          { label: 'd = 3', p: pT[3] },
          { label: 'd = 4', p: pT[4] }
        ], 'gray') +
        renderBars('Calls 2..' + B + ': resampled same q0', 'corr. ' + rhoSC.toFixed(2), [
          { label: 'd = 2', p: pT2 },
          { label: 'd = 3', p: pT3 },
          { label: 'd = 4', p: pT4 }
        ], 'gray');

      const vote2 = (pT[2] + (B - 1) * pT2) / B;
      const vote3 = (pT[3] + (B - 1) * pT3) / B;
      const vote4 = (pT[4] + (B - 1) * pT4) / B;
      const winner = (vote2 >= vote3 && vote2 >= vote4) ? 2 : (vote3 >= vote4 ? 3 : 4);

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
        verdictBox.innerHTML = '<strong>Prediction: y&#770;&#8320; = 3 (Correct)</strong><span>Target bias was low enough for target-only voting to survive, though error correlation remains high (&rho;&#772; = 0.74, B<sub>eff</sub> = ' + beff.toFixed(2) + ').</span>';
      } else {
        verdictBox.className = 'verdict-banner fail';
        verdictBox.innerHTML = '<strong>Prediction: y&#770;&#8320; = ' + winner + ' (Shared Visual Error Preserved)</strong><span>Because all ' + B + ' calls ask the exact same target question, correlated visual bias (&rho;&#772; = 0.74) collapses ' + B + ' calls into only <strong>B<sub>eff</sub> = ' + beff.toFixed(2) + '</strong> effective measurements and locks in the wrong answer.</span>';
      }
      return;
    }

    // QCV Mode
    leftTitle.textContent = 'Frozen VLM Calibrated Measurements (T, A1, A2)';
    rightTitle.textContent = 'Feasible Codebook & Whitened Mahalanobis Energy';
    scoreHdr.textContent = 'Energy E(c; z) \u2193';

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

    // Whitening weights: target has slightly higher residual variance than independent count checks,
    // plus budget B adds extra decorrelated checks scaling total auxiliary evidence.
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
      { d: 3, b: 5, m: 2, feasible: true, label: '(d=3, b=5, m=2)' },
      { d: 2, b: 4, m: 2, feasible: true, label: '(d=2, b=4, m=2)' },
      { d: 2, b: 5, m: 3, feasible: true, label: '(d=2, b=5, m=3)' },
      { d: 4, b: 5, m: 1, feasible: true, label: '(d=4, b=5, m=1)' },
      { d: 2, b: 5, m: 2, feasible: false, label: '(d=2, b=5, m=2)' }
    ];

    candidates.forEach(function (c) { c.E = energy(c.d, c.b, c.m); });
    const feasibleList = candidates.filter(function (c) { return c.feasible; });
    feasibleList.sort(function (a, b) { return a.E - b.E; });
    const best = feasibleList[0];

    // Normalized margin kappa = 2 * ||W eps||_2 / d_tar
    // True codeword is (3, 5, 2); nearest different-target codeword is at squared whitened dist d_tar^2 = 2*wT + 2*wAux
    const rTrue = Math.sqrt(energy(3, 5, 2));
    const dTar = Math.sqrt(2 * wT + 2 * wAux);
    const kappa = (2 * rTrue) / dTar;

    let rowsHtml = '';
    feasibleList.forEach(function (c) {
      const isBest = (c === best);
      const cls = isBest ? (c.d === 3 ? 'winner' : 'wrong-winner') : '';
      rowsHtml += '<tr class="' + cls + '">' +
        '<td>' + c.label + (c.d === 3 ? ' ★' : '') + '</td>' +
        '<td>' + c.b + ' &minus; ' + c.m + ' = ' + c.d + ' &#10003;</td>' +
        '<td>' + c.E.toFixed(2) + (isBest ? ' &larr; min' : '') + '</td>' +
        '</tr>';
    });
    const inf = candidates.find(function (c) { return !c.feasible; });
    rowsHtml += '<tr class="infeasible"><td>' + inf.label + '</td><td>5 &minus; 2 &ne; 2 &#10007;</td><td>infeasible</td></tr>';
    codeRows.innerHTML = rowsHtml;

    statRho.textContent = rhoQCV.toFixed(2);
    statBeff.textContent = beff.toFixed(2);
    statKappa.textContent = kappa.toFixed(2);
    statYhat.textContent = String(best.d);

    if (best.d === 3) {
      verdictBox.className = 'verdict-banner ok';
      verdictBox.innerHTML =
        '<strong>&#10003; Corrected to y&#770;&#8320; = 3 (Ground Truth Recovered)</strong>' +
        '<span>The inconsistent tuple (2, 5, 2) is excluded from C<sub>Q&#772;</sub>. With &kappa; = ' + kappa.toFixed(2) + (kappa < 1 ? ' &lt; 1 (inside deterministic correction boundary)' : '') + ', Mahalanobis projection leverages complementary evidence from A<sub>1</sub> &amp; A<sub>2</sub> (B<sub>eff</sub> = ' + beff.toFixed(2) + ') to override the initial target error.</span>';
    } else {
      verdictBox.className = 'verdict-banner fail';
      verdictBox.innerHTML =
        '<strong>&#10007; Uncorrected: y&#770;&#8320; = ' + best.d + ' (Boundary Exceeded, &kappa; = ' + kappa.toFixed(2) + ' &ge; 1)</strong>' +
        '<span>When auxiliary probes are too noisy relative to target-class separation (&kappa; &ge; 1), residual noise crosses the Eq. (8) margin boundary&mdash;matching the empirical transition in Figure 4. Raise probe reliability or budget B to restore correction.</span>';
    }
  }

  if (btnSC && btnQCV) {
    btnSC.addEventListener('click', function () {
      mode = 'sc';
      btnSC.classList.add('active');
      btnQCV.classList.remove('active');
      updateSim();
    });
    btnQCV.addEventListener('click', function () {
      mode = 'qcv';
      btnQCV.classList.add('active');
      btnSC.classList.remove('active');
      updateSim();
    });
    [sliderBias, sliderAux, sliderBudget].forEach(function (el) {
      el.addEventListener('input', updateSim);
    });
    updateSim();
  }
})();
