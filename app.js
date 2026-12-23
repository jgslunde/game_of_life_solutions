(() => {
  'use strict';

  const PAGE_SIZE = 120;
  const TWO_32 = 4294967296; // 2^32 (exact up to 2^53 in JS Number)
  const COLORS = {
    alive: '#1c1b18',
    aliveSeed: '#bf4326',
    dead: '#ebe7de',
    grid: '#d5cfc2',
    frame: '#b9b1a0',
    frameActive: '#bf4326',
  };

  // Application state
  const state = {
    // Available board datasets (from data/manifest.json or dropped/opened files)
    catalog: [], // [{ id, label, width, height, cells, file, data?, meta? }]
    cache: new Map(), // id -> parsed JSON
    activeId: null,
    loadToken: 0,

    data: null,
    fileName: '',
    filtered: [],
    page: 0,
    filterType: 'all', // 'all' | 'still' | 'osc'
    filterPeriod: 'all',
    sortBy: 'alive',
    search: '',
    elementaryOnly: false,
    showMinSeed: false,
    playing: true,
    fps: 3,
    tick: 0,
    timerId: null,
    visibleCards: [], // { canvas, cycle }

    // Inspector state
    inspIndex: -1, // index into state.filtered
    inspPlaying: true,
    inspStep: 0,
    inspIncludeSeed: false,
    inspDrift: true,
    inspShipWorldPhases: null, // cached unbounded phases[0..P-1] for drift rendering
    inspTimerId: null,
  };

  // DOM references
  const dom = {
    dropOverlay: document.getElementById('drop-overlay'),
    datasetMeta: document.getElementById('dataset-meta'),
    fileInput: document.getElementById('file-input'),
    sizeBar: document.getElementById('size-bar'),
    sizeToggles: document.getElementById('size-toggles'),
    controlsBar: document.getElementById('controls-bar'),
    segButtons: Array.from(document.querySelectorAll('.seg-btn')),
    segShip: document.getElementById('seg-ship'),
    periodSelect: document.getElementById('period-select'),
    sortSelect: document.getElementById('sort-select'),
    searchInput: document.getElementById('search-input'),
    playBtn: document.getElementById('play-btn'),
    stepBtn: document.getElementById('step-btn'),
    fpsRange: document.getElementById('fps-range'),
    fpsReadout: document.getElementById('fps-readout'),
    elemToggleWrap: document.getElementById('elem-toggle-wrap'),
    elemToggle: document.getElementById('elem-toggle'),
    seedToggleWrap: document.getElementById('seed-toggle-wrap'),
    seedToggle: document.getElementById('seed-toggle'),
    emptyState: document.getElementById('empty-state'),
    emptyReason: document.getElementById('empty-reason'),
    shipTableWrap: document.getElementById('ship-table-wrap'),
    shipTableSize: document.getElementById('ship-table-size'),
    shipTable: document.getElementById('ship-table'),
    shipTableNote: document.getElementById('ship-table-note'),
    statusStrip: document.getElementById('status-strip'),
    showingCount: document.getElementById('showing-count'),
    tickReadout: document.getElementById('tick-readout'),
    grid: document.getElementById('specimen-grid'),
    pagination: document.getElementById('pagination'),
    prevPage: document.getElementById('prev-page'),
    nextPage: document.getElementById('next-page'),
    pageInfo: document.getElementById('page-info'),

    inspBackdrop: document.getElementById('inspector-backdrop'),
    inspTitle: document.getElementById('insp-title'),
    inspSubtitle: document.getElementById('insp-subtitle'),
    inspPrev: document.getElementById('insp-prev'),
    inspNext: document.getElementById('insp-next'),
    inspClose: document.getElementById('insp-close'),
    inspCanvas: document.getElementById('insp-canvas'),
    inspPlay: document.getElementById('insp-play'),
    inspStepBack: document.getElementById('insp-step-back'),
    inspStepFwd: document.getElementById('insp-step-fwd'),
    inspPhaseLabel: document.getElementById('insp-phase-label'),
    inspSeedWrap: document.getElementById('insp-seed-wrap'),
    inspSeedToggle: document.getElementById('insp-seed-toggle'),
    inspSeedLabel: document.getElementById('insp-seed-label'),
    inspDriftWrap: document.getElementById('insp-drift-wrap'),
    inspDriftToggle: document.getElementById('insp-drift-toggle'),
    inspDriftLabel: document.getElementById('insp-drift-label'),
    inspMeta: document.getElementById('insp-meta'),
    inspFilmstrip: document.getElementById('insp-filmstrip'),
    filmstripTitle: document.getElementById('filmstrip-title'),
    copyAscii: document.getElementById('copy-ascii'),
    copyRle: document.getElementById('copy-rle'),
    copyFeedback: document.getElementById('copy-feedback'),
  };

  // --------------------------------------------------------------------------
  // Bitmask Helpers (53-bit fast Number path + lossless BigInt path for >53b)
  // --------------------------------------------------------------------------
  function getBit(mask, idx) {
    if (typeof mask === 'bigint') return Number((mask >> BigInt(idx)) & 1n);
    if (idx < 32) return (mask >>> idx) & 1;
    return (Math.floor(mask / TWO_32) >>> (idx - 32)) & 1;
  }

  function popcount32(x) {
    x = x - ((x >>> 1) & 0x55555555);
    x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
    return (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
  }

  function popcount(mask) {
    if (typeof mask === 'bigint') {
      let m = mask;
      let count = 0;
      while (m > 0n) {
        count += popcount32(Number(m & 0xffffffffn));
        m >>= 32n;
      }
      return count;
    }
    const lo = mask >>> 0;
    const hi = Math.floor(mask / TWO_32) >>> 0;
    return popcount32(lo) + (hi ? popcount32(hi) : 0);
  }

  function formatMaskHex(mask) {
    if (typeof mask === 'bigint') return `0x${mask.toString(16)}`;
    return `0x${Math.floor(mask).toString(16)}`;
  }

  function compareMasks(a, b) {
    return a < b ? -1 : a > b ? 1 : 0;
  }

  function stepMask(mask, width, height, torus) {
    const loIn = mask >>> 0;
    const hiIn = Math.floor(mask / TWO_32) >>> 0;
    let loOut = 0;
    let hiOut = 0;

    for (let r = 0; r < height; r++) {
      for (let c = 0; c < width; c++) {
        let nbrs = 0;
        for (let dr = -1; dr <= 1; dr++) {
          for (let dc = -1; dc <= 1; dc++) {
            if (dr === 0 && dc === 0) continue;
            let nr = r + dr;
            let nc = c + dc;
            if (torus) {
              nr = (nr + height) % height;
              nc = (nc + width) % width;
            } else if (nr < 0 || nr >= height || nc < 0 || nc >= width) {
              continue;
            }
            const nIdx = nr * width + nc;
            nbrs += nIdx < 32 ? ((loIn >>> nIdx) & 1) : ((hiIn >>> (nIdx - 32)) & 1);
          }
        }
        const idx = r * width + c;
        const alive = idx < 32 ? ((loIn >>> idx) & 1) : ((hiIn >>> (idx - 32)) & 1);
        if (nbrs === 3 || (alive && nbrs === 2)) {
          if (idx < 32) {
            loOut = (loOut | (1 << idx)) >>> 0;
          } else {
            hiOut = (hiOut | (1 << (idx - 32))) >>> 0;
          }
        }
      }
    }
    return hiOut * TWO_32 + loOut;
  }

  function alignedCyclePhases(cycle, lastTransientMask) {
    if (cycle.phases.length <= 1) return cycle.phases;
    const entry = stepMask(lastTransientMask, state.data.width, state.data.height, state.data.torus);
    const startIdx = cycle.phases.indexOf(entry);
    if (startIdx <= 0) return cycle.phases;
    return cycle.phases.slice(startIdx).concat(cycle.phases.slice(0, startIdx));
  }

  // --------------------------------------------------------------------------
  // Board Rendering (HiDPI Canvas from integer bitmask)
  // --------------------------------------------------------------------------
  function drawBoard(canvas, mask, width, height, maxW, maxH, opts = {}) {
    const gap = opts.gap ?? (maxW >= 200 ? 2 : 1);
    const pad = opts.pad ?? 2;
    const cell = Math.max(
      3,
      Math.floor(Math.min((maxW - pad * 2 - gap * (width - 1)) / width, (maxH - pad * 2 - gap * (height - 1)) / height))
    );
    const drawW = pad * 2 + width * cell + (width - 1) * gap;
    const drawH = pad * 2 + height * cell + (height - 1) * gap;
    const dpr = window.devicePixelRatio || 1;

    if (canvas.width !== Math.round(drawW * dpr) || canvas.height !== Math.round(drawH * dpr)) {
      canvas.width = Math.round(drawW * dpr);
      canvas.height = Math.round(drawH * dpr);
      canvas.style.width = `${drawW}px`;
      canvas.style.height = `${drawH}px`;
    }

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = opts.frameColor || COLORS.frame;
    ctx.fillRect(0, 0, drawW, drawH);

    ctx.fillStyle = COLORS.grid;
    ctx.fillRect(1, 1, drawW - 2, drawH - 2);

    const aliveColor = opts.aliveColor || COLORS.alive;
    const isBig = typeof mask === 'bigint';
    const lo = isBig ? 0 : mask >>> 0;
    const hi = isBig ? 0 : Math.floor(mask / TWO_32) >>> 0;

    for (let r = 0; r < height; r++) {
      const y = pad + r * (cell + gap);
      const rowBase = r * width;
      for (let c = 0; c < width; c++) {
        const idx = rowBase + c;
        const bit = isBig
          ? Number((mask >> BigInt(idx)) & 1n)
          : idx < 32
          ? (lo >>> idx) & 1
          : (hi >>> (idx - 32)) & 1;
        ctx.fillStyle = bit ? aliveColor : COLORS.dead;
        ctx.fillRect(pad + c * (cell + gap), y, cell, cell);
      }
    }
  }

  function maskToAscii(mask, width, height, viewW = width, viewH = height) {
    const rows = [];
    for (let r = 0; r < viewH; r++) {
      let line = '';
      for (let c = 0; c < viewW; c++) {
        line += getBit(mask, r * width + c) ? '#' : '.';
      }
      rows.push(line);
    }
    return rows.join('\n');
  }

  function maskToRle(mask, width, height, boundary, viewW = width, viewH = height) {
    const suffix =
      boundary === 'torus'
        ? `:T${viewW},${viewH}`
        : boundary === 'bounded'
        ? `:P${viewW},${viewH}`
        : '';
    const header = `x = ${viewW}, y = ${viewH}, rule = B3/S23${suffix}`;
    const rowStrings = [];
    for (let r = 0; r < viewH; r++) {
      let raw = '';
      for (let c = 0; c < viewW; c++) {
        raw += getBit(mask, r * width + c) ? 'o' : 'b';
      }
      raw = raw.replace(/b+$/, '');
      rowStrings.push(raw);
    }
    while (rowStrings.length > 0 && rowStrings[rowStrings.length - 1] === '') {
      rowStrings.pop();
    }
    const joined = rowStrings.join('$') + '!';
    const rle = joined.replace(/([bo$])\1+/g, (m, ch) => `${m.length}${ch}`);
    return `${header}\n${rle}`;
  }

  function getBoundary(json) {
    if (json && json.boundary) return json.boundary;
    return json && json.torus ? 'torus' : 'bounded';
  }

  function boundaryLabel(boundary) {
    if (boundary === 'infinite') return 'infinite-plane';
    if (boundary === 'torus') return 'toroidal';
    return 'bounded';
  }

  function formatNumber(n) {
    return typeof n === 'number' ? n.toLocaleString() : '—';
  }

  function formatDuration(ms) {
    if (typeof ms !== 'number') return '';
    return ms < 1000 ? `${ms.toFixed(1)} ms` : `${(ms / 1000).toFixed(2)} s`;
  }

  // --------------------------------------------------------------------------
  // Board-Size Catalog & Toggle Strip
  // --------------------------------------------------------------------------
  function infStepCells(cells) {
    const live = new Set(cells.map(([r, c]) => `${r},${c}`));
    const cnt = new Map();
    for (const [r, c] of cells) {
      for (let dr = -1; dr <= 1; dr++) {
        for (let dc = -1; dc <= 1; dc++) {
          if (dr === 0 && dc === 0) continue;
          const key = `${r + dr},${c + dc}`;
          cnt.set(key, (cnt.get(key) || 0) + 1);
        }
      }
    }
    const nxt = [];
    for (const [key, n] of cnt.entries()) {
      if (n === 3 || (n === 2 && live.has(key))) {
        const [r, c] = key.split(',').map(Number);
        nxt.push([r, c]);
      }
    }
    return nxt;
  }

  // Ships are stored with their first generation only. This calculates all generations of one
  // period. Like the first one, each is moved to the top left corner of the frame.
  function shipPhases(mask, width, height, period) {
    const bits = mask.toString(2); // The last character is cell (0, 0)
    let cells = [];
    for (let i = 0; i < bits.length; i++) {
      if (bits[bits.length - 1 - i] === '1') cells.push([Math.floor(i / width), i % width]);
    }
    const phases = [mask];
    for (let t = 1; t < period; t++) {
      cells = infStepCells(cells);
      const top = Math.min(...cells.map(([r]) => r));
      const left = Math.min(...cells.map(([, c]) => c));
      const digits = new Array(width * height).fill('0');
      for (const [r, c] of cells) digits[digits.length - 1 - ((r - top) * width + c - left)] = '1';
      phases.push(BigInt('0b' + digits.join('')));
    }
    return phases;
  }

  function getWorldShipSequence(cycle, width, height) {
    if (cycle._shipWorld) return cycle._shipWorld;
    const mask0 = cycle.phases[0];
    const pts0 = [];
    for (let r = 0; r < height; r++) {
      for (let c = 0; c < width; c++) {
        if (getBit(mask0, r * width + c)) pts0.push([r, c]);
      }
    }
    // Compute ALL P + 1 unbounded infinite-plane frames: φ0, φ1, ..., φP (= φ0 shifted by +dx,+dy)
    const phases = [pts0];
    let cur = pts0;
    for (let t = 1; t <= cycle.period; t++) {
      cur = infStepCells(cur);
      phases.push(cur);
    }
    let minR = Infinity, maxR = -Infinity, minC = Infinity, maxC = -Infinity;
    for (const ph of phases) {
      for (const [r, c] of ph) {
        if (r < minR) minR = r;
        if (r > maxR) maxR = r;
        if (c < minC) minC = c;
        if (c > maxC) maxC = c;
      }
    }
    const normPhases = phases.map((ph) => ph.map(([r, c]) => [r - minR, c - minC]));
    const seq = {
      phases,
      normPhases,
      minR,
      minC,
      spanW: maxC - minC + 1,
      spanH: maxR - minR + 1,
    };
    cycle._shipWorld = seq;
    return seq;
  }

  function drawCellsOnRect(canvas, cells, gridW, gridH, maxW, maxH, opts = {}) {
    const gap = opts.gap ?? 1;
    const pad = opts.pad ?? 2;
    const wrapX = opts.wrapX ?? false;
    const wrapY = opts.wrapY ?? false;
    const cell = Math.max(
      3,
      Math.floor(Math.min((maxW - pad * 2 - gap * (gridW - 1)) / gridW, (maxH - pad * 2 - gap * (gridH - 1)) / gridH))
    );
    const drawW = pad * 2 + gridW * cell + (gridW - 1) * gap;
    const drawH = pad * 2 + gridH * cell + (gridH - 1) * gap;
    const dpr = window.devicePixelRatio || 1;

    if (canvas.width !== Math.round(drawW * dpr) || canvas.height !== Math.round(drawH * dpr)) {
      canvas.width = Math.round(drawW * dpr);
      canvas.height = Math.round(drawH * dpr);
      canvas.style.width = `${drawW}px`;
      canvas.style.height = `${drawH}px`;
    }

    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    ctx.fillStyle = opts.frameColor || '#4a4740';
    ctx.fillRect(0, 0, drawW, drawH);

    ctx.fillStyle = COLORS.grid;
    ctx.fillRect(1, 1, drawW - 2, drawH - 2);

    const aliveSet = new Set();
    for (const [r, c] of cells) {
      const wr = wrapY ? (((r % gridH) + gridH) % gridH) : r;
      const wc = wrapX ? (((c % gridW) + gridW) % gridW) : c;
      if (wr >= 0 && wr < gridH && wc >= 0 && wc < gridW) {
        aliveSet.add(wr * gridW + wc);
      }
    }

    const aliveColor = opts.aliveColor || COLORS.alive;
    for (let r = 0; r < gridH; r++) {
      const y = pad + r * (cell + gap);
      for (let c = 0; c < gridW; c++) {
        ctx.fillStyle = aliveSet.has(r * gridW + c) ? aliveColor : COLORS.dead;
        ctx.fillRect(pad + c * (cell + gap), y, cell, cell);
      }
    }
  }

  function drawBoardCropped(canvas, mask, fullW, fullH, viewW, viewH, maxW, maxH, opts = {}) {
    if (viewW === fullW && viewH === fullH) {
      drawBoard(canvas, mask, fullW, fullH, maxW, maxH, opts);
      return;
    }
    const cells = [];
    for (let r = 0; r < viewH; r++) {
      const rowBase = r * fullW;
      for (let c = 0; c < viewW; c++) {
        if (getBit(mask, rowBase + c)) cells.push([r, c]);
      }
    }
    drawCellsOnRect(canvas, cells, viewW, viewH, maxW, maxH, {
      ...opts,
      wrapX: false,
      wrapY: false,
    });
  }

  function getCycleViewDims(cycle, data) {
    if (
      data &&
      !(cycle.dx || cycle.dy) &&
      Array.isArray(cycle.minBoard) &&
      cycle.minBoard.length === 2 &&
      (cycle.minBoard[0] < data.width || cycle.minBoard[1] < data.height)
    ) {
      return { w: cycle.minBoard[0], h: cycle.minBoard[1] };
    }
    return { w: data.width, h: data.height };
  }

  function sortCatalog() {
    const rank = (e) => {
      if (e.id === '8x8-ships') return 1;
      if (e.id === 'frontier-ships') return 2;
      if (e.id === 'frontier-oscs') return 3;
      if (e.mode === 'spaceship') return 1;
      if (e.frontier) return 3;
      return 0;
    };
    state.catalog.sort((a, b) => {
      const ra = rank(a);
      const rb = rank(b);
      if (ra !== rb) return ra - rb;
      if (a.cells !== b.cells) return a.cells - b.cells;
      if (a.height !== b.height) return b.height - a.height;
      if (a.width !== b.width) return a.width - b.width;
      return a.id.localeCompare(b.id);
    });
  }

  function renderSizeBar(loadingId = null) {
    if (state.catalog.length === 0) {
      dom.sizeBar.hidden = true;
      return;
    }
    dom.sizeBar.hidden = false;
    dom.sizeToggles.innerHTML = '';

    const frag = document.createDocumentFragment();
    let seenNormal = false;
    let addedSep = false;
    for (const entry of state.catalog) {
      const isShipEntry = entry.mode === 'spaceship';
      const isSpecialEntry = isShipEntry || Boolean(entry.frontier);
      if (isSpecialEntry && seenNormal && !addedSep) {
        const sep = document.createElement('span');
        sep.className = 'size-sep';
        sep.setAttribute('aria-hidden', 'true');
        frag.appendChild(sep);
        addedSep = true;
      }
      if (!isSpecialEntry) seenNormal = true;

      const btn = document.createElement('button');
      btn.type = 'button';
      const totalNovel = isSpecialEntry
        ? (entry.elementaryCycles ?? entry.uniqueSymmetryCycles ?? 0)
        : ((entry.staticCount || 0) + (entry.oscillatorCount || 0) + (entry.spaceshipCount || 0));
      const isEmptyBoard = !isSpecialEntry && entry.pruned && totalNovel === 0;
      btn.className = 'size-btn' + (isSpecialEntry ? ' is-ship' : '') + (isEmptyBoard ? ' is-empty' : '');
      if (entry.id === state.activeId) btn.classList.add('active');
      if (entry.id === loadingId) btn.classList.add('loading');
      btn.textContent = entry.label;

      const tipParts = [
        isShipEntry
          ? `${entry.label} (unique elementary infinite-plane spaceships)`
          : entry.frontier
          ? `${entry.label} (frontier high-period elementary oscillators)`
          : `${entry.label} (${boundaryLabel(entry.boundary || (entry.torus ? 'torus' : 'infinite'))})`,
      ];
      if (isShipEntry) {
        tipParts.push(`${formatNumber(totalNovel)} unique spaceships`);
        if (entry.prunedComposite) tipParts.push(`${formatNumber(entry.prunedComposite)} flotillas pruned`);
      } else if (entry.frontier) {
        tipParts.push(`${formatNumber(totalNovel)} unique elementary oscillators`);
      } else if (entry.pruned) {
        if (totalNovel === 0) {
          tipParts.push('0 novel patterns (all from smaller boards / composites)');
        } else {
          const bits = [];
          if (entry.staticCount) bits.push(`${formatNumber(entry.staticCount)} static`);
          if (entry.oscillatorCount) bits.push(`${formatNumber(entry.oscillatorCount)} osc`);
          if (entry.spaceshipCount) bits.push(`${formatNumber(entry.spaceshipCount)} ship`);
          tipParts.push(`${formatNumber(totalNovel)} unique novel (${bits.join(', ')})`);
        }
      } else if (entry.symmetryDedup && entry.uniqueSymmetryCycles != null) {
        tipParts.push(`${formatNumber(entry.uniqueSymmetryCycles)} sym-unique (${formatNumber(entry.uniqueConcreteCycles)} total)`);
      } else if (entry.uniqueConcreteCycles != null) {
        tipParts.push(`${formatNumber(entry.uniqueConcreteCycles)} cycles`);
      }
      if (entry.maxPeriod != null && totalNovel > 0) {
        tipParts.push(`max p=${entry.maxPeriod}`);
      }
      if (entry.runtimeMs != null) {
        tipParts.push(formatDuration(entry.runtimeMs));
      }
      btn.title = tipParts.join(' · ');

      btn.addEventListener('click', () => selectCatalogEntry(entry.id));
      frag.appendChild(btn);
    }
    dom.sizeToggles.appendChild(frag);
  }

  async function selectCatalogEntry(id, updateUrl = true) {
    const entry = state.catalog.find((e) => e.id === id);
    if (!entry) return;

    const myToken = ++state.loadToken;
    if (state.cache.has(id)) {
      state.activeId = id;
      renderSizeBar();
      loadDataset(state.cache.get(id), entry.file || `${entry.id}.json`);
      if (updateUrl && window.location.protocol !== 'file:') {
        const url = new URL(window.location.href);
        url.searchParams.set('size', id);
        url.searchParams.delete('file');
        window.history.replaceState(null, '', url.toString());
      }
      return;
    }

    if (!entry.file && !entry.staticFile && !entry.oscillatorsFile && !entry.spaceshipsFile) return;
    renderSizeBar(id);
    const loadLabel =
      entry.file ||
      [entry.staticFile, entry.oscillatorsFile, entry.spaceshipsFile].filter(Boolean).join(' + ');
    dom.datasetMeta.textContent = `Loading ${entry.label}…`;

    try {
      let json;
      if (entry.staticFile || entry.oscillatorsFile || entry.spaceshipsFile) {
        const fetchOpt = (p) =>
          p
            ? fetch(p, { cache: 'no-store' }).then((r) => {
                if (!r.ok) throw new Error(`HTTP ${r.status} (${p})`);
                return r.json();
              })
            : Promise.resolve(null);
        const [staticJson, oscJson, shipJson] = await Promise.all([
          fetchOpt(entry.staticFile),
          fetchOpt(entry.oscillatorsFile),
          fetchOpt(entry.spaceshipsFile),
        ]);
        if (myToken !== state.loadToken) return;
        const base = staticJson || oscJson || shipJson;
        const combinedCycles = [
          ...(staticJson ? staticJson.cycles : []),
          ...(oscJson ? oscJson.cycles : []),
          ...(shipJson ? shipJson.cycles : []),
        ].map((c, idx) => ({ ...c, id: idx + 1 }));
        json = {
          ...base,
          patternFilter:
            (staticJson && oscJson) || shipJson ? 'all' : (base.patternFilter || 'all'),
          elementaryCycles:
            (staticJson ? staticJson.elementaryCycles || 0 : 0) +
            (oscJson ? oscJson.elementaryCycles || 0 : 0) +
            (shipJson ? shipJson.elementaryCycles || 0 : 0),
          cycles: combinedCycles,
        };
      } else {
        const resp = await fetch(entry.file, { cache: 'no-store' });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        json = await resp.json();
        if (myToken !== state.loadToken) return;
      }

      state.cache.set(id, json);
      state.activeId = id;
      renderSizeBar();
      loadDataset(json, loadLabel);

      if (updateUrl && window.location.protocol !== 'file:') {
        const url = new URL(window.location.href);
        url.searchParams.set('size', id);
        url.searchParams.delete('file');
        window.history.replaceState(null, '', url.toString());
      }
    } catch (err) {
      if (myToken !== state.loadToken) return;
      renderSizeBar();
      showEmptyState(`Failed to load ${loadLabel}: ${err.message}`);
    }
  }

  function registerLocalDataset(json, fileName) {
    const boundary = getBoundary(json);
    const isShip = json.mode === 'spaceship';
    const pf = json.patternFilter;
    const bSuffix = boundary === 'torus' ? '_torus' : boundary === 'bounded' ? '_bounded' : '';
    const fSuffix = isShip ? '-ships' : (pf === 'static' ? '-static' : pf === 'oscillators' ? '-osc' : '');
    const id = `${json.width}x${json.height}${bSuffix}${fSuffix}`;
    const bTag = boundary === 'torus' ? 'T' : boundary === 'bounded' ? 'B' : '';
    const fTag = isShip ? ' ships' : (pf === 'static' ? ' static' : pf === 'oscillators' ? ' osc' : '');
    const label = `${json.width}×${json.height}${bTag}${fTag}`;
    const maxP = json.cycles.reduce((m, c) => (c.period > m ? c.period : m), 0);

    state.cache.set(id, json);
    const existing = state.catalog.find((e) => e.id === id);
    const entry = {
      id,
      label,
      width: json.width,
      height: json.height,
      cells: json.width * json.height,
      file: fileName,
      mode: json.mode,
      boundary,
      torus: boundary === 'torus',
      uniqueConcreteCycles: json.uniqueConcreteCycles ?? json.cycles.length,
      uniqueSymmetryCycles: json.uniqueSymmetryCycles,
      maxPeriod: maxP,
      runtimeMs: json.runtimeMs,
    };
    if (existing) {
      Object.assign(existing, entry);
    } else {
      state.catalog.push(entry);
      sortCatalog();
    }
    return id;
  }

  // --------------------------------------------------------------------------
  // Dataset Loading & Validation
  // --------------------------------------------------------------------------
  function loadDataset(json, fileName) {
    if (!json || typeof json.width !== 'number' || typeof json.height !== 'number' || !Array.isArray(json.cycles)) {
      showEmptyState(`"${fileName}" does not look like a life_cycles JSON export (missing width, height, or cycles array).`);
      return;
    }

    json.cycles.forEach((c, idx) => {
      if (!c.phases && !c.phaseHex && c.maskHex && (c.dx || c.dy)) {
        // Only calculated when the ship is shown for the first time
        Object.defineProperty(c, 'phases', {
          configurable: true,
          get() {
            const phases = shipPhases(BigInt(c.maskHex), json.width, json.height, c.period);
            Object.defineProperty(c, 'phases', { value: phases });
            return phases;
          },
        });
      } else if ((!Array.isArray(c.phases) || c.phases.length === 0) && Array.isArray(c.phaseHex) && c.phaseHex.length > 0) {
        c.phases = c.phaseHex.map((h) => BigInt(h));
      } else if (!Array.isArray(c.phases) || c.phases.length === 0) {
        const fallback = c.cycleMask ?? c.mask ?? (c.maskHex ? BigInt(c.maskHex) : 0);
        c.phases = [fallback];
      }
      if (c.mask == null && c.maskHex) c.mask = BigInt(c.maskHex);
      if (c.cycleMask == null && c.cycleMaskHex) c.cycleMask = BigInt(c.cycleMaskHex);
      if (c.id == null) c.id = idx + 1;
    });

    state.data = json;
    state.fileName = fileName;
    state.page = 0;
    state.tick = 0;
    state.filterType = 'all';
    state.filterPeriod = 'all';
    state.search = '';
    state.showMinSeed = false;

    dom.searchInput.value = '';
    dom.seedToggle.checked = false;
    dom.segButtons.forEach((b) => b.classList.toggle('active', b.dataset.filter === 'all'));

    // Populate period dropdown
    const periodCounts = new Map();
    for (const c of json.cycles) {
      periodCounts.set(c.period, (periodCounts.get(c.period) || 0) + 1);
    }
    const periods = Array.from(periodCounts.keys()).sort((a, b) => a - b);
    dom.periodSelect.innerHTML = '<option value="all">Any</option>';
    for (const p of periods) {
      const opt = document.createElement('option');
      opt.value = String(p);
      opt.textContent = `p=${p} (${formatNumber(periodCounts.get(p))})`;
      dom.periodSelect.appendChild(opt);
    }

    const hasBasins = Boolean(json.hasBasins);
    const basinOpt = dom.sortSelect.querySelector('option[value="basin"]');
    if (basinOpt) basinOpt.disabled = !hasBasins;
    if (!hasBasins && state.sortBy === 'basin') {
      state.sortBy = 'alive';
      dom.sortSelect.value = 'alive';
    }
    const anySparserSeed = hasBasins && json.cycles.some((c) => c.minSeed && c.minSeed.stepsToCycle > 0);
    dom.seedToggleWrap.hidden = !anySparserSeed;

    const hasComposites = json.cycles.some((c) => c.elementary === false);
    const hasDecomp = json.cycles.some((c) => typeof c.elementary === 'boolean');
    dom.elemToggleWrap.hidden = !hasComposites;
    if (!hasComposites) {
      state.elementaryOnly = false;
      dom.elemToggle.checked = false;
    } else {
      dom.elemToggle.checked = state.elementaryOnly;
    }

    const boundary = getBoundary(json);
    const isShipDataset = json.mode === 'spaceship';
    const hasInlineShips = !isShipDataset && json.cycles.some((c) => Boolean(c.dx || c.dy));
    const pf = json.patternFilter;
    // Adapt segmented filter labels for spaceship datasets (All / Orthogonal / Diagonal)
    dom.segButtons.forEach((b) => {
      if (b.dataset.filter === 'still') b.textContent = isShipDataset ? 'Orthogonal' : 'Still lifes';
      if (b.dataset.filter === 'osc') b.textContent = isShipDataset ? 'Diagonal' : 'Oscillators';
    });
    if (dom.segShip) {
      dom.segShip.hidden = !hasInlineShips;
    }

    const elemTotal = hasDecomp ? json.cycles.filter((c) => c.elementary).length : null;
    const scopeTag = isShipDataset
      ? 'spaceships'
      : pf === 'static'
      ? `${boundaryLabel(boundary)} · static only`
      : pf === 'oscillators'
      ? `${boundaryLabel(boundary)} · oscillators only`
      : boundaryLabel(boundary);
    const parts = [
      isShipDataset && json.pruned
        ? `≤ ${json.width}×${json.height} ${scopeTag}`
        : `${json.width}×${json.height} ${scopeTag}`,
      isShipDataset
        ? `${formatNumber(json.cycles.length)} unique elementary spaceships`
        : json.pruned
        ? `${formatNumber(json.cycles.length)} unique novel pattern${json.cycles.length === 1 ? '' : 's'}`
        : pf === 'static' || pf === 'oscillators'
        ? `${formatNumber(json.cycles.length)} ${pf === 'static' ? 'still lifes' : 'oscillators'}`
        : json.symmetryDedup
        ? `${formatNumber(json.cycles.length)} sym-unique (${formatNumber(json.uniqueConcreteCycles)} total)`
        : `${formatNumber(json.cycles.length)} cycles`,
    ];
    if (json.pruned) {
      const pSm = json.prunedFromSmaller || 0;
      const pCo = json.prunedComposite || 0;
      if (isShipDataset && pCo > 0) {
        parts.push(`${formatNumber(pCo)} flotillas pruned`);
      } else if (pSm + pCo > 0) {
        parts.push(`pruned ${formatNumber(pSm)} smaller + ${formatNumber(pCo)} composite`);
      }
    } else if (elemTotal != null) {
      parts.push(`${formatNumber(elemTotal)} elementary`);
    }
    if (!isShipDataset && !json.pruned) {
      if (json.uniqueSymmetryCycles != null && !json.symmetryDedup) {
        parts.push(`${formatNumber(json.uniqueSymmetryCycles)} sym-unique`);
      } else if (json.symmetryDedup) {
        parts.push('rot/refl merged');
      }
    }
    if (hasBasins && json.totalStates) {
      const repPct = ((100 * json.repeatingStates) / json.totalStates).toFixed(1);
      if (json.escapedStates != null && boundary === 'infinite') {
        const escPct = ((100 * json.escapedStates) / json.totalStates).toFixed(1);
        parts.push(`${repPct}% repeat · ${escPct}% escape`);
      } else {
        parts.push(`${repPct}% survive`);
      }
    } else if (json.totalStates) {
      parts.push(`2^${json.width * json.height} states`);
    }
    if (json.runtimeMs != null) {
      parts.push(`computed in ${formatDuration(json.runtimeMs)}`);
    }
    dom.datasetMeta.textContent = parts.join('  ·  ');

    dom.emptyState.hidden = true;
    dom.controlsBar.hidden = false;
    dom.statusStrip.hidden = false;

    renderShipTable();
    closeInspector();
    applyFiltersAndRender();
    restartGridClock();
  }

  function showEmptyState(message) {
    dom.datasetMeta.textContent = 'No dataset loaded';
    dom.emptyReason.textContent = message;
    dom.emptyState.hidden = false;
    dom.controlsBar.hidden = true;
    dom.shipTableWrap.hidden = true;
    dom.statusStrip.hidden = true;
    dom.grid.innerHTML = '';
    dom.pagination.hidden = true;
  }

  function readFileList(fileList) {
    const files = Array.from(fileList || []).filter((f) => f && f.name.toLowerCase().endsWith('.json'));
    if (files.length === 0) return;

    let loadedCount = 0;
    let firstValidId = null;

    files.forEach((file) => {
      const reader = new FileReader();
      reader.onload = () => {
        try {
          const parsed = JSON.parse(String(reader.result));
          if (parsed && typeof parsed.width === 'number' && typeof parsed.height === 'number' && Array.isArray(parsed.cycles)) {
            const id = registerLocalDataset(parsed, file.name);
            if (!firstValidId) firstValidId = id;
          }
        } catch (err) {
          if (files.length === 1) {
            showEmptyState(`Could not parse "${file.name}" as JSON: ${err.message}`);
          }
        } finally {
          loadedCount += 1;
          if (loadedCount === files.length && firstValidId) {
            renderSizeBar();
            // Prefer 4x3 if dropped in a batch, otherwise the first loaded file
            const pick = files.length > 1 && state.cache.has('4x3') ? '4x3' : firstValidId;
            selectCatalogEntry(pick, false);
          }
        }
      };
      reader.readAsText(file);
    });
  }

  // --------------------------------------------------------------------------
  // Ship Table: number of ships per size (columns), direction, speed and period (rows)
  // --------------------------------------------------------------------------
  // Largest size in each column
  const SIZE_LIMITS = {
    cells: [20, 40, 60, 80, 100, 150, 200, 250, Infinity],
    box: [10, 15, 20, 25, 30, 40, 50, 60, Infinity],
  };

  // Width and height of the smallest box that contains the pattern in all generations
  function boxOf(cycle) {
    return cycle.minBoard ?? [state.data.width, state.data.height];
  }

  function renderShipTable() {
    dom.shipTableWrap.hidden = state.data.mode !== 'spaceship';
    if (dom.shipTableWrap.hidden) return;

    const sizeKind = dom.shipTableSize.value;
    const limits = SIZE_LIMITS[sizeKind];
    const rows = new Map(); // one entry per direction, speed and period
    const totals = limits.map(() => 0);
    for (const c of state.data.cycles) {
      const dx = Math.abs(c.dx);
      const dy = Math.abs(c.dy);
      const direction = dx === 0 || dy === 0 ? 'Orthogonal' : dx === dy ? 'Diagonal' : 'Oblique';
      const speed = (c.speed || `(${dx},${dy})c/${c.period}`).split(' ')[0]; // "c/3 orth" -> "c/3"
      const key = `${direction} ${speed} ${c.period}`;
      if (!rows.has(key)) {
        const cellsPerGeneration = Math.max(dx, dy) / c.period;
        rows.set(key, { direction, speed, period: c.period, cellsPerGeneration, counts: limits.map(() => 0) });
      }
      const size = sizeKind === 'cells' ? c.cycleMinAlive ?? c.alive : Math.max(...boxOf(c));
      const column = limits.findIndex((limit) => size <= limit);
      rows.get(key).counts[column] += 1;
      totals[column] += 1;
    }

    // Orthogonal first, then from fast to slow
    const order = ['Orthogonal', 'Diagonal', 'Oblique'];
    const sorted = Array.from(rows.values()).sort(
      (a, b) =>
        order.indexOf(a.direction) - order.indexOf(b.direction) ||
        b.cellsPerGeneration - a.cellsPerGeneration ||
        a.period - b.period
    );

    dom.shipTable.innerHTML = '';
    const addRow = (texts, cellTag, className) => {
      const tr = document.createElement('tr');
      tr.className = className;
      for (const text of texts) {
        const td = document.createElement(cellTag);
        td.textContent = typeof text === 'number' ? formatNumber(text) : text;
        if (typeof text === 'number') td.className = text === 0 ? 'count zero' : 'count';
        tr.appendChild(td);
      }
      dom.shipTable.appendChild(tr);
    };
    // Columns without any ship are left out
    const columns = limits.map((_, i) => i).filter((i) => totals[i] > 0);
    const sum = (counts) => counts.reduce((a, b) => a + b, 0);
    const label = (i) =>
      i === 0 ? `≤ ${limits[0]}` : limits[i] === Infinity ? `> ${limits[i - 1]}` : `${limits[i - 1] + 1}–${limits[i]}`;
    addRow(['Direction', 'Speed', 'Period', ...columns.map(label), 'Total'], 'th', 'table-head');
    sorted.forEach((r) => {
      addRow([r.direction, r.speed, `p=${r.period}`, ...columns.map((i) => r.counts[i]), sum(r.counts)], 'td', '');
    });
    addRow(['All ships', '', '', ...columns.map((i) => totals[i]), sum(totals)], 'td', 'table-total');
    dom.shipTableNote.textContent = state.data.note || '';
  }

  // --------------------------------------------------------------------------
  // Filtering, Sorting & Grid Rendering
  // --------------------------------------------------------------------------
  function applyFiltersAndRender() {
    if (!state.data) return;

    const q = state.search.trim().toLowerCase();
    const isShipDataset = state.data.mode === 'spaceship';
    const list = state.data.cycles.filter((c) => {
      if (state.elementaryOnly && c.elementary === false) return false;
      if (isShipDataset) {
        const isOrth = (c.dx === 0) !== (c.dy === 0);
        const isDiag = c.dx !== 0 && Math.abs(c.dx) === Math.abs(c.dy);
        if (state.filterType === 'still' && !isOrth) return false;
        if (state.filterType === 'osc' && !isDiag) return false;
      } else {
        const isShipCard = Boolean(c.dx || c.dy);
        if (state.filterType === 'still' && (isShipCard || c.period !== 1)) return false;
        if (state.filterType === 'osc' && (isShipCard || c.period < 2)) return false;
        if (state.filterType === 'ship' && !isShipCard) return false;
      }
      if (state.filterPeriod !== 'all' && String(c.period) !== state.filterPeriod) return false;

      if (q) {
        const idStr = `#${c.id}`;
        const maskHex = (c.maskHex || formatMaskHex(c.mask)).toLowerCase();
        const cycHex = (c.cycleMaskHex || '').toLowerCase();
        const pStr = `p=${c.period}`;
        const nameStr = (c.name || '').toLowerCase();
        const speedStr = (c.speed || '').toLowerCase();
        if (
          !idStr.includes(q) &&
          String(c.id) !== q &&
          !maskHex.includes(q) &&
          !cycHex.includes(q) &&
          !nameStr.includes(q) &&
          !speedStr.includes(q) &&
          pStr !== q
        ) {
          return false;
        }
      }
      return true;
    });

    list.sort((a, b) => {
      switch (state.sortBy) {
        case 'period':
          if (b.period !== a.period) return b.period - a.period;
          if (a.alive !== b.alive) return a.alive - b.alive;
          return compareMasks(a.mask, b.mask);
        case 'basin':
          if ((b.basinSize || 0) !== (a.basinSize || 0)) return (b.basinSize || 0) - (a.basinSize || 0);
          return a.id - b.id;
        case 'mask':
          return compareMasks(a.mask, b.mask);
        case 'box':
        case 'box-desc': {
          const areaDiff = boxOf(a)[0] * boxOf(a)[1] - boxOf(b)[0] * boxOf(b)[1];
          if (areaDiff !== 0) return state.sortBy === 'box' ? areaDiff : -areaDiff;
          const aliveDiff = (a.cycleMinAlive ?? a.alive) - (b.cycleMinAlive ?? b.alive);
          return aliveDiff || compareMasks(a.mask, b.mask);
        }
        case 'alive':
        case 'alive-desc':
        default: {
          const aAlive = state.showMinSeed && a.minSeed ? a.minSeed.alive : a.cycleMinAlive ?? a.alive;
          const bAlive = state.showMinSeed && b.minSeed ? b.minSeed.alive : b.cycleMinAlive ?? b.alive;
          if (aAlive !== bAlive) return state.sortBy === 'alive-desc' ? bAlive - aAlive : aAlive - bAlive;
          if (a.period !== b.period) return a.period - b.period;
          return compareMasks(a.mask, b.mask);
        }
      }
    });

    state.filtered = list;
    const totalPages = Math.max(1, Math.ceil(list.length / PAGE_SIZE));
    if (state.page >= totalPages) state.page = totalPages - 1;

    renderGridPage();
  }

  function renderGridPage() {
    const data = state.data;
    const total = state.filtered.length;
    const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
    const start = state.page * PAGE_SIZE;
    const end = Math.min(total, start + PAGE_SIZE);
    const slice = state.filtered.slice(start, end);

    dom.grid.innerHTML = '';
    state.visibleCards = [];

    if (total === 0) {
      const empty = document.createElement('div');
      empty.className = 'no-matches';
      if (data.cycles.length === 0 && data.pruned) {
        const prunedTot = (data.prunedFromSmaller || 0) + (data.prunedComposite || 0);
        empty.textContent = `No unique novel patterns on ${data.width}×${data.height} — all ${formatNumber(prunedTot || data.uniqueSymmetryCycles || 0)} patterns on this board already appear on smaller boards or are composites.`;
      } else {
        empty.textContent = 'No patterns match the current filter.';
      }
      dom.grid.appendChild(empty);
    } else {
      const frag = document.createDocumentFragment();
      slice.forEach((cycle, localIdx) => {
        const filteredIdx = start + localIdx;
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'specimen-card';
        btn.dataset.index = String(filteredIdx);

        const head = document.createElement('div');
        head.className = 'card-head';
        const idEl = document.createElement('span');
        idEl.className = 'card-id';
        idEl.textContent = `#${String(cycle.id).padStart(2, '0')}`;
        const isShip = Boolean(cycle.dx || cycle.dy);
        const pEl = document.createElement('span');
        pEl.className = 'card-period' + (cycle.period > 1 ? ' is-osc' : '');
        if (isShip) {
          const sx = cycle.dx >= 0 ? `+${cycle.dx}` : `${cycle.dx}`;
          const sy = cycle.dy >= 0 ? `+${cycle.dy}` : `${cycle.dy}`;
          pEl.textContent = `p=${cycle.period} (${sx},${sy})`;
        } else {
          pEl.textContent = cycle.period === 1 ? 'still' : `p=${cycle.period}`;
        }
        head.append(idEl, pEl);

        const canvasWrap = document.createElement('div');
        canvasWrap.className = 'card-canvas-wrap';
        const canvas = document.createElement('canvas');
        canvasWrap.appendChild(canvas);

        const foot = document.createElement('div');
        foot.className = 'card-foot';
        const leftStat = document.createElement('span');
        const showingSeed = state.showMinSeed && cycle.minSeed && cycle.minSeed.stepsToCycle > 0;
        const aliveCount = showingSeed ? cycle.minSeed.alive : (cycle.cycleMinAlive ?? cycle.alive);
        const aliveRange =
          !showingSeed && cycle.cycleMaxAlive != null && cycle.cycleMaxAlive !== cycle.cycleMinAlive
            ? `${cycle.cycleMinAlive}–${cycle.cycleMaxAlive}`
            : String(aliveCount);
        leftStat.textContent = data.hasBasins
          ? `${aliveRange} alive · ${formatNumber(cycle.basinSize)}`
          : `${aliveRange} alive`;

        const rightStat = document.createElement('span');
        const displayMask = showingSeed ? cycle.minSeed.mask : (cycle.cycleMask ?? cycle.mask);
        rightStat.textContent = formatMaskHex(displayMask);
        foot.append(leftStat, rightStat);

        btn.append(head, canvasWrap, foot);

        if (cycle.name) {
          const nameTag = document.createElement('div');
          nameTag.className = 'card-comp-tag' + (cycle.elementary ? ' is-elem' : '');
          const mb = Array.isArray(cycle.minBoard) && cycle.minBoard.length === 2
            ? `${cycle.minBoard[0]}×${cycle.minBoard[1]}`
            : null;
          const showMb =
            mb &&
            (cycle.minBoard[0] !== data.width || cycle.minBoard[1] !== data.height) &&
            !cycle.name.includes(mb);
          nameTag.textContent = showMb ? `${mb} · ${cycle.name}` : cycle.name;
          btn.appendChild(nameTag);
        } else if (cycle.elementary === false && cycle.components > 1) {
          const compTag = document.createElement('div');
          compTag.className = 'card-comp-tag';
          const perStr = Array.isArray(cycle.componentPeriods) && cycle.componentPeriods.length === cycle.components
            ? ` · p=${cycle.componentPeriods.join('+')}`
            : '';
          compTag.textContent = `composite · ${cycle.components} parts${perStr}`;
          btn.appendChild(compTag);
        }

        if (cycle.minSeed && cycle.minSeed.stepsToCycle > 0) {
          const seedTag = document.createElement('div');
          seedTag.className = 'card-seed-tag';
          seedTag.textContent = showingSeed
            ? `seed → cycle in ${cycle.minSeed.stepsToCycle} step${cycle.minSeed.stepsToCycle === 1 ? '' : 's'}`
            : `min seed: ${cycle.minSeed.alive} alive (+${cycle.minSeed.stepsToCycle})`;
          btn.appendChild(seedTag);
        }

        btn.addEventListener('click', () => openInspector(filteredIdx));
        frag.appendChild(btn);
        state.visibleCards.push({ canvas, cycle });
      });
      dom.grid.appendChild(frag);
    }

    if (total === 0) {
      dom.showingCount.textContent = `0 of ${formatNumber(data.cycles.length)} patterns`;
    } else if (total <= PAGE_SIZE) {
      dom.showingCount.textContent = `Showing ${formatNumber(total)} of ${formatNumber(data.cycles.length)} patterns`;
    } else {
      dom.showingCount.textContent = `Showing ${formatNumber(start + 1)}–${formatNumber(end)} of ${formatNumber(total)} matching (${formatNumber(data.cycles.length)} total)`;
    }

    dom.pagination.hidden = totalPages <= 1;
    if (totalPages > 1) {
      dom.prevPage.disabled = state.page === 0;
      dom.nextPage.disabled = state.page >= totalPages - 1;
      dom.pageInfo.textContent = `Page ${state.page + 1} / ${totalPages}`;
    }

    drawVisibleCards();
  }

  function drawVisibleCards() {
    if (!state.data) return;
    const { width, height } = state.data;
    dom.tickReadout.textContent = `t = ${state.tick}`;

    for (const item of state.visibleCards) {
      const c = item.cycle;
      const isShip = Boolean(c.dx || c.dy);

      if (isShip) {
        // Animate spaceships moving across an open grid in their TRUE travel direction
        // (horizontal runway for dx!=0, dy==0 so LWSS/MWSS/HWSS fly left-to-right,
        //  square arena for diagonal gliders!)
        const sw = getWorldShipSequence(c, width, height);
        const p = c.period;
        const k = state.tick % p;
        const nCyc = Math.floor(state.tick / p);
        const isHoriz = c.dy === 0 && c.dx !== 0;
        if (isHoriz) {
          const gridW = Math.max(14, sw.spanW + 4);
          const gridH = Math.max(7, sw.spanH + 2);
          const yOff = Math.floor((gridH - sw.spanH) / 2);
          const shifted = sw.normPhases[k].map(([r, col]) => [r + yOff, col + 1 + nCyc * c.dx]);
          drawCellsOnRect(item.canvas, shifted, gridW, gridH, 148, 108, {
            gap: 1,
            pad: 2,
            wrapX: true,
            wrapY: false,
            aliveColor: COLORS.alive,
            frameColor: '#8b8374',
          });
        } else {
          const gridS = Math.max(12, sw.spanW + 2, sw.spanH + 2);
          const shifted = sw.normPhases[k].map(([r, col]) => [r + 1 + nCyc * c.dy, col + 1 + nCyc * c.dx]);
          drawCellsOnRect(item.canvas, shifted, gridS, gridS, 148, 108, {
            gap: 1,
            pad: 2,
            wrapX: true,
            wrapY: true,
            aliveColor: COLORS.alive,
            frameColor: '#8b8374',
          });
        }
        continue;
      }

      let mask;
      let aliveColor = COLORS.alive;

      if (state.showMinSeed && c.minSeed && c.minSeed.stepsToCycle > 0) {
        const trans = c.minSeed.transientPhases || [c.minSeed.mask];
        const aligned = alignedCyclePhases(c, trans[trans.length - 1]);
        const totalFrames = trans.length + aligned.length;
        const idx = state.tick % totalFrames;
        if (idx < trans.length) {
          mask = trans[idx];
          aliveColor = COLORS.aliveSeed;
        } else {
          mask = aligned[idx - trans.length];
        }
      } else {
        mask = c.phases[state.tick % c.phases.length];
      }

      const vd = getCycleViewDims(c, state.data);
      drawBoardCropped(item.canvas, mask, width, height, vd.w, vd.h, 146, 108, {
        aliveColor,
        frameColor: c.period > 1 ? '#8b8374' : COLORS.frame,
      });
    }
  }

  function restartGridClock() {
    if (state.timerId !== null) {
      clearInterval(state.timerId);
      state.timerId = null;
    }
    dom.playBtn.textContent = state.playing ? 'Pause' : 'Play';
    dom.fpsReadout.textContent = `${state.fps} Hz`;
    if (state.playing && state.data) {
      state.timerId = setInterval(() => {
        if (state.inspIndex >= 0) return;
        state.tick += 1;
        drawVisibleCards();
      }, Math.round(1000 / state.fps));
    }
  }

  // --------------------------------------------------------------------------
  // Detail Inspector Modal
  // --------------------------------------------------------------------------
  function getInspectorFrames(cycle) {
    const frames = [];
    if (state.inspIncludeSeed && cycle.minSeed && cycle.minSeed.stepsToCycle > 0) {
      const trans = cycle.minSeed.transientPhases || [cycle.minSeed.mask];
      trans.forEach((m, i) => {
        frames.push({ mask: m, transient: true, label: `seed +${i}` });
      });
      const aligned = alignedCyclePhases(cycle, trans[trans.length - 1]);
      aligned.forEach((m, i) => {
        frames.push({ mask: m, transient: false, label: cycle.period === 1 ? 'cycle' : `φ${i}` });
      });
      return frames;
    }
    cycle.phases.forEach((m, i) => {
      frames.push({ mask: m, transient: false, label: cycle.period === 1 ? 'cycle' : `φ${i}` });
    });
    return frames;
  }

  function openInspector(filteredIndex) {
    if (filteredIndex < 0 || filteredIndex >= state.filtered.length) return;
    state.inspIndex = filteredIndex;
    state.inspStep = 0;
    state.inspPlaying = true;

    const cycle = state.filtered[filteredIndex];
    const hasSeedLeadIn = Boolean(cycle.minSeed && cycle.minSeed.stepsToCycle > 0);
    state.inspIncludeSeed = hasSeedLeadIn && state.showMinSeed;

    dom.inspBackdrop.hidden = false;
    document.body.style.overflow = 'hidden';

    const bLabel = boundaryLabel(getBoundary(state.data));
    const isShipSub = Boolean(cycle.dx || cycle.dy);
    dom.inspTitle.textContent = cycle.name ? `#${cycle.id} — ${cycle.name}` : `Pattern #${cycle.id}`;
    if (isShipSub) {
      const sx = cycle.dx >= 0 ? `+${cycle.dx}` : `${cycle.dx}`;
      const sy = cycle.dy >= 0 ? `+${cycle.dy}` : `${cycle.dy}`;
      const mbStr = Array.isArray(cycle.minBoard) && cycle.minBoard.length === 2
        ? `${cycle.minBoard[0]}×${cycle.minBoard[1]} minimal board`
        : `${state.data.width}×${state.data.height}`;
      dom.inspSubtitle.textContent = `Period-${cycle.period} spaceship · offset (${sx}, ${sy})${cycle.speed ? ` [${cycle.speed}]` : ''} · ${mbStr}`;
    } else {
      const vd = getCycleViewDims(cycle, state.data);
      dom.inspSubtitle.textContent =
        cycle.period === 1
          ? `Still life (period 1) · ${vd.w}×${vd.h} ${bLabel}`
          : `Period-${cycle.period} oscillator · ${vd.w}×${vd.h} ${bLabel}`;
    }

    dom.inspPrev.disabled = filteredIndex <= 0;
    dom.inspNext.disabled = filteredIndex >= state.filtered.length - 1;

    state.inspShipWorldPhases = isShipSub ? getWorldShipSequence(cycle, state.data.width, state.data.height) : null;

    dom.inspSeedWrap.hidden = !hasSeedLeadIn;
    if (hasSeedLeadIn) {
      dom.inspSeedToggle.checked = state.inspIncludeSeed;
      dom.inspSeedLabel.textContent = `Include lead-in from minimal seed (${cycle.minSeed.alive} alive, ${cycle.minSeed.stepsToCycle} step${cycle.minSeed.stepsToCycle === 1 ? '' : 's'})`;
    }

    dom.inspDriftWrap.hidden = !isShipSub;
    if (isShipSub) {
      dom.inspDriftToggle.checked = state.inspDrift;
    }

    const isShip = Boolean(cycle.dx || cycle.dy);
    const cycMask = cycle.cycleMask ?? cycle.mask;
    const rows = [
      ['Period', isShip ? `${cycle.period} (spaceship)` : `${cycle.period} (${cycle.period === 1 ? 'still life' : 'oscillator'})`],
      [
        'Alive on cycle',
        cycle.cycleMaxAlive != null && cycle.cycleMaxAlive !== cycle.cycleMinAlive
          ? `${cycle.cycleMinAlive}–${cycle.cycleMaxAlive}`
          : String(cycle.cycleMinAlive ?? cycle.alive),
      ],
      ['Canonical mask', `${cycle.cycleMaskHex || formatMaskHex(cycMask)} (${cycMask})`],
    ];

    if (isShip) {
      const sx = cycle.dx >= 0 ? `+${cycle.dx}` : `${cycle.dx}`;
      const sy = cycle.dy >= 0 ? `+${cycle.dy}` : `${cycle.dy}`;
      rows.push(['Offset / velocity', `(${sx}, ${sy})${cycle.speed ? ` · ${cycle.speed}` : ''}`]);
      if (cycle.bboxWidth && cycle.bboxHeight) {
        const envPart =
          cycle.envelopeWidth && cycle.envelopeHeight
            ? ` (co-moving ${cycle.envelopeWidth}×${cycle.envelopeHeight})`
            : '';
        rows.push(['Tight bounding box', `${cycle.bboxWidth}×${cycle.bboxHeight}${envPart}`]);
      }
      if (cycle.name) {
        rows.push(['Classification', cycle.name]);
      }
    }

    if (Array.isArray(cycle.minBoard) && cycle.minBoard.length === 2) {
      rows.push(['Minimal board', `${cycle.minBoard[0]}×${cycle.minBoard[1]}`]);
    }
    if (cycle.source) {
      rows.push(['Discovered via', cycle.source]);
    }

    if (typeof cycle.elementary === 'boolean') {
      if (cycle.elementary) {
        rows.push(['Structure', 'Elementary (irreducible)']);
      } else {
        const partsDesc = Array.isArray(cycle.componentPeriods) && cycle.componentPeriods.length === cycle.components
          ? `: p=${cycle.componentPeriods.join(' + ')}`
          : '';
        rows.push(['Structure', `Composite (${cycle.components} independent parts${partsDesc})`]);
      }
    }

    if (cycle.placements != null) {
      rows.push(['Symmetry placements', `${cycle.placements}×`]);
    }
    if (state.data.hasBasins && cycle.basinSize != null) {
      const pct = state.data.totalStates ? ((100 * cycle.basinSize) / state.data.totalStates).toFixed(2) : null;
      rows.push(['Basin of attraction', pct ? `${formatNumber(cycle.basinSize)} (${pct}%)` : formatNumber(cycle.basinSize)]);
    }
    if (cycle.minSeed) {
      const s = cycle.minSeed;
      const seedDesc =
        s.stepsToCycle > 0
          ? `${s.alive} alive, ${s.maskHex} (${s.stepsToCycle} step${s.stepsToCycle === 1 ? '' : 's'} to cycle)`
          : `same as cycle (${s.alive} alive)`;
      rows.push(['Minimal seed', seedDesc]);
    }

    dom.inspMeta.innerHTML = '';
    rows.forEach(([k, v]) => {
      const dt = document.createElement('dt');
      dt.textContent = k;
      const dd = document.createElement('dd');
      dd.textContent = v;
      dom.inspMeta.append(dt, dd);
    });

    dom.copyFeedback.textContent = '';
    buildInspectorFilmstrip();
    renderInspectorFrame();
    restartInspectorClock();
  }

  function closeInspector() {
    if (state.inspTimerId !== null) {
      clearInterval(state.inspTimerId);
      state.inspTimerId = null;
    }
    state.inspIndex = -1;
    dom.inspBackdrop.hidden = true;
    document.body.style.overflow = '';
  }

  function buildInspectorFilmstrip() {
    const cycle = state.filtered[state.inspIndex];
    const isShip = Boolean(cycle.dx || cycle.dy);
    const { width, height } = state.data;

    dom.inspFilmstrip.innerHTML = '';

    if (isShip && state.inspShipWorldPhases) {
      // Show ALL P + 1 frames on the SAME fixed world viewport so φ0 and φP
      // visibly show the identical pattern shifted by (+dx, +dy)!
      const sw = state.inspShipWorldPhases;
      const sx = cycle.dx >= 0 ? `+${cycle.dx}` : `${cycle.dx}`;
      const sy = cycle.dy >= 0 ? `+${cycle.dy}` : `${cycle.dy}`;
      dom.filmstripTitle.textContent = `Full cycle on fixed grid: φ0 → φ${cycle.period} (= φ0 shifted ${sx}, ${sy})`;

      sw.normPhases.forEach((cells, idx) => {
        const isReturn = idx === cycle.period;
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'film-frame' + (isReturn ? ' is-return' : '');
        btn.dataset.frameIdx = String(idx);

        const cvs = document.createElement('canvas');
        drawCellsOnRect(cvs, cells, sw.spanW, sw.spanH, 88, 64, {
          gap: 1,
          pad: 2,
          wrapX: false,
          wrapY: false,
          aliveColor: COLORS.alive,
          frameColor: isReturn ? COLORS.frameActive : COLORS.frame,
        });

        const lbl = document.createElement('span');
        lbl.className = 'film-frame-label';
        lbl.textContent = isReturn ? `φ${idx}=φ0 · ${cells.length}` : `φ${idx} · ${cells.length}`;

        btn.append(cvs, lbl);
        btn.addEventListener('click', () => {
          state.inspDrift = false;
          dom.inspDriftToggle.checked = false;
          state.inspStep = idx;
          state.inspPlaying = false;
          restartInspectorClock();
          renderInspectorFrame();
        });
        dom.inspFilmstrip.appendChild(btn);
      });
      return;
    }

    const frames = getInspectorFrames(cycle);
    const showReturn = cycle.period > 1 && !state.inspIncludeSeed;
    dom.filmstripTitle.textContent = state.inspIncludeSeed
      ? `Lead-in (${frames.length - cycle.period}) + Cycle phases (${cycle.period})`
      : cycle.period > 1
      ? `Full cycle: φ0 → φ${cycle.period} (= φ0)`
      : `Still life (unchanged at every step)`;

    const displayFrames = showReturn
      ? frames.concat([{ mask: frames[0].mask, transient: false, isReturn: true, label: `φ${cycle.period}=φ0` }])
      : frames;

    displayFrames.forEach((f, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'film-frame' + (f.transient ? ' is-transient' : '') + (f.isReturn ? ' is-return' : '');
      btn.dataset.frameIdx = String(idx);

      const cvs = document.createElement('canvas');
      const vd = getCycleViewDims(cycle, state.data);
      drawBoardCropped(cvs, f.mask, width, height, vd.w, vd.h, 72, 60, {
        gap: 1,
        aliveColor: f.transient ? COLORS.aliveSeed : COLORS.alive,
      });

      const lbl = document.createElement('span');
      lbl.className = 'film-frame-label';
      lbl.textContent = `${f.label} · ${popcount(f.mask)}`;

      btn.append(cvs, lbl);
      btn.addEventListener('click', () => {
        state.inspStep = f.isReturn ? 0 : idx;
        state.inspPlaying = false;
        restartInspectorClock();
        renderInspectorFrame();
      });
      dom.inspFilmstrip.appendChild(btn);
    });
  }

  function renderInspectorFrame() {
    if (state.inspIndex < 0) return;
    const cycle = state.filtered[state.inspIndex];
    const isShip = Boolean(cycle.dx || cycle.dy);

    if (isShip && state.inspShipWorldPhases) {
      const sw = state.inspShipWorldPhases;
      const p = cycle.period;
      const sx = cycle.dx >= 0 ? `+${cycle.dx}` : `${cycle.dx}`;
      const sy = cycle.dy >= 0 ? `+${cycle.dy}` : `${cycle.dy}`;

      if (state.inspDrift) {
        const t = state.inspStep;
        const k = ((t % p) + p) % p;
        const nCyc = Math.floor(t / p);
        const isHoriz = cycle.dy === 0 && cycle.dx !== 0;
        if (isHoriz) {
          const gridW = Math.max(18, sw.spanW + 8);
          const gridH = Math.max(9, sw.spanH + 2);
          const yOff = Math.floor((gridH - sw.spanH) / 2);
          const shifted = sw.normPhases[k].map(([r, c]) => [r + yOff, c + 2 + nCyc * cycle.dx]);
          drawCellsOnRect(dom.inspCanvas, shifted, gridW, gridH, 286, 224, {
            gap: 1,
            pad: 3,
            wrapX: true,
            wrapY: false,
            aliveColor: COLORS.alive,
            frameColor: '#4a4740',
          });
        } else {
          const gridS = Math.max(16, sw.spanW + 6, sw.spanH + 6);
          const shifted = sw.normPhases[k].map(([r, c]) => [r + 3 + nCyc * cycle.dy, c + 3 + nCyc * cycle.dx]);
          drawCellsOnRect(dom.inspCanvas, shifted, gridS, gridS, 268, 268, {
            gap: 1,
            pad: 3,
            wrapX: true,
            wrapY: true,
            aliveColor: COLORS.alive,
            frameColor: '#4a4740',
          });
        }
        dom.inspPhaseLabel.textContent = `t=${t} (φ${k} · ${sw.normPhases[k].length} alive · shift ${nCyc * cycle.dx},${nCyc * cycle.dy})`;
        const frameNodes = dom.inspFilmstrip.querySelectorAll('.film-frame');
        const hiIdx = (t > 0 && k === 0) ? p : k;
        frameNodes.forEach((el, i) => el.classList.toggle('active', i === hiIdx));
      } else {
        // Single-cycle fixed-grid view: steps through ALL P + 1 frames φ0 → ... → φP (= φ0 shifted!)
        const totalSteps = p + 1;
        const idx = ((state.inspStep % totalSteps) + totalSteps) % totalSteps;
        state.inspStep = idx;
        const isReturn = idx === p;
        const cells = sw.normPhases[idx];
        drawCellsOnRect(dom.inspCanvas, cells, sw.spanW, sw.spanH, 268, 224, {
          gap: 2,
          pad: 3,
          wrapX: false,
          wrapY: false,
          aliveColor: COLORS.alive,
          frameColor: isReturn ? COLORS.frameActive : '#4a4740',
        });
        dom.inspPhaseLabel.textContent = isReturn
          ? `φ${p} = φ0 shifted (${sx}, ${sy}) (${p + 1}/${p + 1}) · ${cells.length} alive`
          : `φ${idx} (${idx + 1}/${p + 1}) · ${cells.length} alive`;
        const frameNodes = dom.inspFilmstrip.querySelectorAll('.film-frame');
        frameNodes.forEach((el, i) => el.classList.toggle('active', i === idx));
      }
      return;
    }

    const frames = getInspectorFrames(cycle);
    const idx = ((state.inspStep % frames.length) + frames.length) % frames.length;
    state.inspStep = idx;
    const current = frames[idx];

    const vd = getCycleViewDims(cycle, state.data);
    drawBoardCropped(dom.inspCanvas, current.mask, state.data.width, state.data.height, vd.w, vd.h, 268, 224, {
      gap: 2,
      pad: 3,
      aliveColor: current.transient ? COLORS.aliveSeed : COLORS.alive,
      frameColor: current.transient ? COLORS.frameActive : '#4a4740',
    });

    dom.inspPhaseLabel.textContent = `${current.label} (${idx + 1}/${frames.length}) · ${popcount(current.mask)} alive · ${formatMaskHex(current.mask)}`;

    const frameNodes = dom.inspFilmstrip.querySelectorAll('.film-frame');
    frameNodes.forEach((el, i) => el.classList.toggle('active', i === idx));
  }

  function restartInspectorClock() {
    if (state.inspTimerId !== null) {
      clearInterval(state.inspTimerId);
      state.inspTimerId = null;
    }
    if (state.inspIndex < 0) return;
    const cycle = state.filtered[state.inspIndex];
    const frames = getInspectorFrames(cycle);
    const canAnimate = frames.length > 1;
    dom.inspPlay.disabled = !canAnimate;
    dom.inspPlay.textContent = state.inspPlaying && canAnimate ? 'Pause' : 'Play';

    if (state.inspPlaying && canAnimate) {
      state.inspTimerId = setInterval(() => {
        const curCycle = state.filtered[state.inspIndex];
        const isShip = Boolean(curCycle.dx || curCycle.dy);
        if (isShip && state.inspDrift) {
          state.inspStep += 1;
        } else if (isShip) {
          state.inspStep = (state.inspStep + 1) % (curCycle.period + 1);
        } else {
          const curFrames = getInspectorFrames(curCycle);
          state.inspStep = (state.inspStep + 1) % curFrames.length;
        }
        renderInspectorFrame();
      }, Math.round(1000 / state.fps));
    }
  }

  function copyCurrentPattern(format) {
    if (state.inspIndex < 0) return;
    const cycle = state.filtered[state.inspIndex];
    const frames = getInspectorFrames(cycle);
    const safeIdx = ((state.inspStep % frames.length) + frames.length) % frames.length;
    const mask = frames[safeIdx].mask;
    const isShip = Boolean(cycle.dx || cycle.dy);
    const vd = isShip && cycle.bboxWidth && cycle.bboxHeight
      ? { w: cycle.bboxWidth, h: cycle.bboxHeight }
      : getCycleViewDims(cycle, state.data);
    const text =
      format === 'rle'
        ? maskToRle(mask, state.data.width, state.data.height, getBoundary(state.data), vd.w, vd.h)
        : maskToAscii(mask, state.data.width, state.data.height, vd.w, vd.h);

    const done = () => {
      dom.copyFeedback.textContent = `Copied ${format.toUpperCase()}`;
      setTimeout(() => {
        if (dom.copyFeedback.textContent === `Copied ${format.toUpperCase()}`) {
          dom.copyFeedback.textContent = '';
        }
      }, 1800);
    };

    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
    } else {
      fallbackCopy(text, done);
    }
  }

  function fallbackCopy(text, cb) {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand('copy');
      cb();
    } finally {
      document.body.removeChild(ta);
    }
  }

  // --------------------------------------------------------------------------
  // Event Wiring
  // --------------------------------------------------------------------------
  dom.fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files.length > 0) {
      readFileList(e.target.files);
    }
    e.target.value = '';
  });

  let dragDepth = 0;
  window.addEventListener('dragenter', (e) => {
    e.preventDefault();
    dragDepth += 1;
    dom.dropOverlay.classList.add('visible');
  });
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('dragleave', () => {
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dom.dropOverlay.classList.remove('visible');
  });
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    dragDepth = 0;
    dom.dropOverlay.classList.remove('visible');
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      readFileList(e.dataTransfer.files);
    }
  });

  dom.segButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.filterType = btn.dataset.filter;
      state.page = 0;
      dom.segButtons.forEach((b) => b.classList.toggle('active', b === btn));
      applyFiltersAndRender();
    });
  });

  dom.periodSelect.addEventListener('change', () => {
    state.filterPeriod = dom.periodSelect.value;
    state.page = 0;
    applyFiltersAndRender();
  });

  dom.sortSelect.addEventListener('change', () => {
    state.sortBy = dom.sortSelect.value;
    state.page = 0;
    applyFiltersAndRender();
  });

  dom.shipTableSize.addEventListener('change', renderShipTable);

  dom.searchInput.addEventListener('input', () => {
    state.search = dom.searchInput.value;
    state.page = 0;
    applyFiltersAndRender();
  });

  dom.playBtn.addEventListener('click', () => {
    state.playing = !state.playing;
    restartGridClock();
  });

  dom.stepBtn.addEventListener('click', () => {
    state.playing = false;
    state.tick += 1;
    restartGridClock();
    drawVisibleCards();
  });

  dom.fpsRange.addEventListener('input', () => {
    state.fps = Number(dom.fpsRange.value);
    restartGridClock();
    if (state.inspIndex >= 0) restartInspectorClock();
  });

  dom.elemToggle.addEventListener('change', () => {
    state.elementaryOnly = dom.elemToggle.checked;
    state.page = 0;
    applyFiltersAndRender();
  });

  dom.seedToggle.addEventListener('change', () => {
    state.showMinSeed = dom.seedToggle.checked;
    state.tick = 0;
    applyFiltersAndRender();
  });

  dom.prevPage.addEventListener('click', () => {
    if (state.page > 0) {
      state.page -= 1;
      renderGridPage();
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  });

  dom.nextPage.addEventListener('click', () => {
    const totalPages = Math.ceil(state.filtered.length / PAGE_SIZE);
    if (state.page < totalPages - 1) {
      state.page += 1;
      renderGridPage();
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  });

  dom.inspClose.addEventListener('click', closeInspector);
  dom.inspBackdrop.addEventListener('click', (e) => {
    if (e.target === dom.inspBackdrop) closeInspector();
  });
  dom.inspPrev.addEventListener('click', () => {
    if (state.inspIndex > 0) openInspector(state.inspIndex - 1);
  });
  dom.inspNext.addEventListener('click', () => {
    if (state.inspIndex < state.filtered.length - 1) openInspector(state.inspIndex + 1);
  });
  dom.inspPlay.addEventListener('click', () => {
    state.inspPlaying = !state.inspPlaying;
    restartInspectorClock();
  });
  dom.inspStepBack.addEventListener('click', () => {
    state.inspPlaying = false;
    state.inspStep -= 1;
    restartInspectorClock();
    renderInspectorFrame();
  });
  dom.inspStepFwd.addEventListener('click', () => {
    state.inspPlaying = false;
    state.inspStep += 1;
    restartInspectorClock();
    renderInspectorFrame();
  });
  dom.inspSeedToggle.addEventListener('change', () => {
    state.inspIncludeSeed = dom.inspSeedToggle.checked;
    state.inspStep = 0;
    buildInspectorFilmstrip();
    renderInspectorFrame();
    restartInspectorClock();
  });

  dom.inspDriftToggle.addEventListener('change', () => {
    state.inspDrift = dom.inspDriftToggle.checked;
    state.inspStep = 0;
    renderInspectorFrame();
    restartInspectorClock();
  });
  dom.copyAscii.addEventListener('click', () => copyCurrentPattern('ascii'));
  dom.copyRle.addEventListener('click', () => copyCurrentPattern('rle'));

  window.addEventListener('keydown', (e) => {
    if (e.target && ['INPUT', 'SELECT', 'SUMMARY'].includes(e.target.tagName)) {
      if (e.key === 'Escape') e.target.blur();
      return;
    }

    if (state.inspIndex >= 0) {
      if (e.key === 'Escape') {
        closeInspector();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        if (state.inspIndex > 0) openInspector(state.inspIndex - 1);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        if (state.inspIndex < state.filtered.length - 1) openInspector(state.inspIndex + 1);
      } else if (e.key === ' ') {
        e.preventDefault();
        state.inspPlaying = !state.inspPlaying;
        restartInspectorClock();
      } else if (e.key === '.') {
        e.preventDefault();
        state.inspPlaying = false;
        state.inspStep += 1;
        restartInspectorClock();
        renderInspectorFrame();
      } else if (e.key === ',') {
        e.preventDefault();
        state.inspPlaying = false;
        state.inspStep -= 1;
        restartInspectorClock();
        renderInspectorFrame();
      }
      return;
    }

    if (!state.data) return;
    if (e.key === ' ') {
      e.preventDefault();
      state.playing = !state.playing;
      restartGridClock();
    } else if (e.key === '.') {
      e.preventDefault();
      state.playing = false;
      state.tick += 1;
      restartGridClock();
      drawVisibleCards();
    }
  });

  // --------------------------------------------------------------------------
  // Startup: load data/manifest.json (populates board-size toggle) or ?file=...
  // --------------------------------------------------------------------------
  async function tryAutoLoad() {
    const params = new URLSearchParams(window.location.search);
    const explicitFile = params.get('file');
    const requestedSize = params.get('size');

    // First try loading data/manifest.json to populate the board-size toggle
    try {
      const mResp = await fetch('data/manifest.json', { cache: 'no-store' });
      if (mResp.ok) {
        const manifest = await mResp.json();
        if (Array.isArray(manifest.datasets) && manifest.datasets.length > 0) {
          state.catalog = manifest.datasets.map((d) => ({
            id: d.id,
            label: d.label || `${d.width}×${d.height}`,
            width: d.width,
            height: d.height,
            cells: d.cells || d.width * d.height,
            file: d.file,
            staticFile: d.staticFile,
            oscillatorsFile: d.oscillatorsFile,
            spaceshipsFile: d.spaceshipsFile,
            staticCount: d.staticCount,
            oscillatorCount: d.oscillatorCount,
            spaceshipCount: d.spaceshipCount || 0,
            mode: d.mode,
            frontier: Boolean(d.frontier),
            boundary: d.boundary || manifest.boundary || (d.torus ? 'torus' : 'infinite'),
            torus: Boolean(d.torus),
            symmetryDedup: Boolean(d.symmetryDedup),
            pruned: Boolean(d.pruned),
            prunedFromSmaller: d.prunedFromSmaller || 0,
            prunedComposite: d.prunedComposite || 0,
            uniqueConcreteCycles: d.uniqueConcreteCycles,
            uniqueSymmetryCycles: d.uniqueSymmetryCycles,
            elementaryCycles: d.elementaryCycles,
            maxPeriod: d.maxPeriod,
            runtimeMs: d.runtimeMs,
          }));
          sortCatalog();
          renderSizeBar();

          if (!explicitFile) {
            const preferred =
              (requestedSize && state.catalog.find((e) => e.id === requestedSize)?.id) ||
              (state.catalog.find((e) => e.id === '3x3')?.id) ||
              (state.catalog.find((e) => e.id === '4x4')?.id) ||
              state.catalog[0].id;
            await selectCatalogEntry(preferred, false);
            return;
          }
        }
      }
    } catch (_err) {
      // Fall through to single-file attempt or file picker prompt
    }

    const targetFile = explicitFile || 'data/static_4x3.json';
    try {
      const resp = await fetch(targetFile, { cache: 'no-store' });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const json = await resp.json();
      const id = registerLocalDataset(json, targetFile);
      state.activeId = id;
      renderSizeBar();
      loadDataset(json, targetFile);
    } catch (_err) {
      const hint =
        window.location.protocol === 'file:'
          ? 'Opened directly from disk — choose or drop one or more JSON files from data/ (or serve this folder via python3 -m http.server 8000 for automatic board-size switching).'
          : `Could not auto-load "${targetFile}". Choose or drop any JSON file exported by life_cycles.`;
      showEmptyState(hint);
    }
  }

  tryAutoLoad();
})();
