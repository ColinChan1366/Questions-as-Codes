(() => {
  const lab = document.getElementById('qcv-lab');
  if (!lab) return;

  const find = selector => lab.querySelector(selector);
  const modes = lab.querySelectorAll('[data-mode]');
  const presets = lab.querySelectorAll('[data-preset]');
  const direct = find('#lab-direct');
  const count = find('#lab-count');
  const calls = find('#lab-calls');
  const chart = find('#lab-chart');
  const settings = {
    qcv: [['Correction', 32, 84], ['Weak check', 32, 57], ['Tie', 32, 68]],
    sc: [['Repeated error', 32, 5], ['Strong vote', 72, 5], ['Even odds', 50, 5]]
  };
  let mode = 'qcv';

  // Exact probability of a majority of independent, identically distributed votes.
  function majority(p, n) {
    let probability = 0;
    let choose = 1;
    for (let k = 0; k <= n; k++) {
      if (k > n / 2) probability += choose * p ** k * (1 - p) ** (n - k);
      choose *= (n - k) / (k + 1);
    }
    return probability;
  }

  function percent(p) {
    if (p > 0 && p < 0.0005) return '<0.1%';
    if (p < 1 && p > 0.9995) return '>99.9%';
    return (p * 100).toFixed(1) + '%';
  }

  // One chart unit has the same length on both axes. The QCV toy model
  // uses identity whitening, with codewords (0, 0) and (1, 1).
  const side = 220;
  const x = p => 65 + side * p;
  const y = p => 248 - side * p;

  function plot(p, q, winner, n) {
    const project = mode === 'qcv';
    const yLabel = project ? 'P(5 bicycles)' : 'P(majority picks 3)';
    const parts = [
      '<g stroke="var(--line)" stroke-width="1">',
      '<rect x="65" y="28" width="220" height="220" fill="var(--paper)"/>',
      ...[0.25, 0.5, 0.75].map(t => `<path d="M${x(t)},28 v220 M65,${y(t)} h220"/>`),
      '</g>',
      ...[0, 0.5, 1].map(t => `
        <text class="lab-tick" x="${x(t)}" y="266" text-anchor="middle">${100 * t}%</text>
        <text class="lab-tick" x="53" y="${y(t) + 4}" text-anchor="end">${100 * t}%</text>`),
      '<text transform="translate(14 138) rotate(-90)" text-anchor="middle">' + yLabel + '</text>',
      '<text x="175" y="287" text-anchor="middle">P(3 more bicycles)</text>'
    ];

    if (project) {
      // Inside this arc, the distance to the true code is less than half
      // the separation. The actual tie boundary is the line p + q = 1.
      const r = side / Math.SQRT2;
      parts.push(`
        <path d="M285,28 h-${r} A${r} ${r} 0 0 0 285 ${28 + r} Z" fill="var(--tint)"/>
        <path d="M${285 - r},28 A${r} ${r} 0 0 0 285 ${28 + r}" fill="none" stroke="var(--blue)" stroke-width="1.6"/>
        <path d="M65,28 L285,248" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="5 4"/>
        <text x="91" y="266" class="lab-end">2 more</text>
        <text x="285" y="15" text-anchor="end" class="lab-end">3 more</text>`);
      for (const endpoint of [0, 1]) {
        if (winner === null || winner === endpoint) {
          parts.push(`
            <line x1="${x(p)}" y1="${y(q)}" x2="${x(endpoint)}" y2="${y(endpoint)}" stroke="var(--ink)" stroke-width="1.8"/>
            <circle cx="${x(endpoint)}" cy="${y(endpoint)}" r="10" fill="var(--paper)" stroke="var(--blue)" stroke-width="1.6"/>`);
        }
        parts.push(`<circle cx="${x(endpoint)}" cy="${y(endpoint)}" r="5" fill="var(--blue)"/>`);
      }
    } else {
      const points = Array.from({ length: 101 }, (_, i) => x(i / 100) + ',' + y(majority(i / 100, n)));
      parts.push(`
        <path d="M65,248 L285,28" stroke="var(--muted)" stroke-width="1.5" stroke-dasharray="5 4"/>
        <polyline points="${points.join(' ')}" fill="none" stroke="var(--blue)" stroke-width="2.5"/>
        <path d="M${x(p)},248 V${y(q)} H65" fill="none" stroke="var(--orange)" stroke-width="1.5"/>`);
    }

    parts.push(`<path d="M0,-8 L8,0 L0,8 L-8,0 Z" transform="translate(${x(p)} ${y(q)})" fill="var(--orange)" stroke="var(--paper)" stroke-width="1.8"/>`);
    chart.innerHTML = parts.join('');
    chart.setAttribute('aria-label', project
      ? `Projection at ${direct.value}% support for 3 more and ${count.value}% support for 5 bicycles. ${winner === null ? 'Both answers are equally close.' : 'The closest answer is ' + (winner + 2) + '.'}`
      : `At ${direct.value}% support for 3 per vote, a majority of ${n} votes picks 3 with probability ${percent(q)}.`);
    find('.lab-dot').textContent = project ? 'Model' : 'Current setting';
    find('.lab-line').textContent = project ? 'κ = 1' : 'Majority';
    find('.lab-dash').textContent = project ? 'Tie' : 'Single vote';
  }

  function update() {
    const project = mode === 'qcv';
    const second = project ? count : calls;
    const a = direct.valueAsNumber;
    const b = second.valueAsNumber;
    const p = a / 100;
    const q = project ? b / 100 : majority(p, b);

    count.parentElement.hidden = !project;
    calls.parentElement.hidden = project;
    for (const control of [direct, second]) {
      const label = control.value + (control === calls ? '' : '%');
      control.setAttribute('aria-valuetext', label);
      find('output[for="' + control.id + '"]').value = label;
    }
    modes.forEach(button => button.setAttribute('aria-pressed', button.dataset.mode === mode));
    presets.forEach((button, i) => {
      const [name, first, next] = settings[mode][i];
      button.textContent = name;
      button.setAttribute('aria-pressed', a === first && b === next);
    });

    // Integer percentages avoid floating-point ambiguity on the decision line.
    const offset = project ? a + b - 100 : a - 50;
    const winner = offset === 0 ? null : Number(offset > 0);
    const scores = project
      ? [p ** 2 + q ** 2, (1 - p) ** 2 + (1 - q) ** 2].map(value => value.toFixed(4))
      : [percent(1 - q), percent(q)];

    find('#lab-metric').textContent = project ? 'Squared distance ↓' : 'Win chance ↑';
    lab.querySelectorAll('tbody tr').forEach((row, i) => {
      row.classList.toggle('lab-chosen', winner === i);
      row.lastElementChild.textContent = scores[i];
    });
    find('#lab-explainer').textContent = project
      ? 'Both questions have equal weight. The model picks the closer point. Inside the shaded region (κ < 1), it always recovers 3.'
      : 'Each vote answers the same question independently. The curve gives the exact chance that a majority picks 3 under this assumption.';

    let result, reason;
    if (project) {
      const kappa = Math.SQRT2 * Math.hypot(1 - p, 1 - q);
      const relation = (100 - a) ** 2 + (100 - b) ** 2 - 5000;
      result = winner === null ? 'Tie' : winner ? (a < 50 ? 'Corrected to 3' : 'Correct answer · 3') : 'Incorrect answer · 2';
      const explanation = winner === null ? 'Both answers are equally close.'
        : winner ? 'Together, the estimates favor five bicycles.' : 'The two estimates favor four bicycles.';
      const bound = relation < 0 ? 'Recovery is guaranteed' : relation === 0 ? 'The point is on the margin' : 'Recovery is not guaranteed';
      reason = `${explanation} ${bound} (κ = ${kappa.toFixed(4)}).`;
    } else {
      result = winner === null ? 'Even odds' : (winner + 2) + ' is more likely';
      reason = `With ${b} votes, the chance of a correct majority is ${percent(q)}, compared with ${a}% for one vote.`;
    }
    find('#lab-result').textContent = result;
    find('#lab-reason').textContent = reason;
    plot(p, q, winner, b);
  }

  modes.forEach(button => button.addEventListener('click', () => {
    mode = button.dataset.mode;
    update();
  }));
  presets.forEach((button, i) => button.addEventListener('click', () => {
    const [, a, b] = settings[mode][i];
    direct.value = a;
    (mode === 'qcv' ? count : calls).value = b;
    update();
  }));
  lab.addEventListener('input', update);
  update();
  lab.hidden = false;
})();
