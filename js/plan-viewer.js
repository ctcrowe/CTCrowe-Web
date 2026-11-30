// Floor plan viewer: loads an SVG drawn in feet, adds pan/zoom, layer toggles,
// a foot grid, a cursor readout, and an overlay group for generated layouts.
// Pure helpers (formatting, viewBox math) are exported for Node tests.
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.PlanViewer = api;
})(typeof self !== 'undefined' ? self : this, function () {
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const MIN_WIDTH_FT = 4;     // most zoomed in
  const MAX_WIDTH_FT = 600;   // most zoomed out

  // 12.5 -> 12'-6", -0.25 -> -0'-3". Rounds to the nearest inch.
  function formatFeetInches(feet) {
    const sign = feet < 0 ? '-' : '';
    let inches = Math.round(Math.abs(feet) * 12);
    const ft = Math.floor(inches / 12);
    inches -= ft * 12;
    return `${sign}${ft}'-${inches}"`;
  }

  // Zoom a viewBox {x, y, w, h} by `factor` (>1 zooms in) around the point (cx, cy),
  // keeping that point fixed on screen. Clamped to MIN/MAX width.
  function zoomViewBox(vb, factor, cx, cy) {
    const w = Math.min(MAX_WIDTH_FT, Math.max(MIN_WIDTH_FT, vb.w / factor));
    const k = w / vb.w;
    return { x: cx - (cx - vb.x) * k, y: cy - (cy - vb.y) * k, w, h: vb.h * k };
  }

  // Grow a content box {x, y, w, h} to match a viewport's aspect ratio, centered.
  function fitViewBox(box, viewportW, viewportH, pad = 0.03) {
    const aspect = viewportW / viewportH;
    let w = box.w * (1 + 2 * pad), h = box.h * (1 + 2 * pad);
    if (w / h > aspect) h = w / aspect; else w = h * aspect;
    return { x: box.x + box.w / 2 - w / 2, y: box.y + box.h / 2 - h / 2, w, h };
  }

  function parseViewBox(str) {
    const [x, y, w, h] = String(str).trim().split(/[\s,]+/).map(Number);
    return { x, y, w, h };
  }

  // ── Browser-only viewer ──
  // `svgText` is optional: pass null to use an <svg> already inside `container`.
  function mount(container, svgText, { onCursor } = {}) {
    if (svgText) container.innerHTML = svgText.replace(/^<\?xml[^>]*>\s*/, '');
    const svg = container.querySelector('svg');
    if (!svg) throw new Error('no <svg> found in the plan viewer');
    svg.removeAttribute('width');
    svg.removeAttribute('height');
    svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
    const content = parseViewBox(svg.getAttribute('viewBox'));

    // Grid (under the drawing) and overlay (on top) groups.
    const defs = document.createElementNS(SVG_NS, 'defs');
    defs.innerHTML = `
      <pattern id="grid-1" width="1" height="1" patternUnits="userSpaceOnUse">
        <path d="M1 0H0V1" fill="none" class="grid-minor"/>
      </pattern>
      <pattern id="grid-5" width="5" height="5" patternUnits="userSpaceOnUse">
        <rect width="5" height="5" fill="url(#grid-1)"/>
        <path d="M5 0H0V5" fill="none" class="grid-major"/>
      </pattern>`;
    svg.prepend(defs);
    const grid = document.createElementNS(SVG_NS, 'rect');
    grid.id = 'grid';
    grid.setAttribute('x', -1000); grid.setAttribute('y', -1000);
    grid.setAttribute('width', 2000); grid.setAttribute('height', 2000);
    grid.setAttribute('fill', 'url(#grid-5)');
    defs.after(grid);
    const overlay = document.createElementNS(SVG_NS, 'g');
    overlay.id = 'overlay';
    svg.append(overlay);

    let vb;
    let fitBox = content; // what "Fit" frames: the whole drawing, or a chosen area
    const apply = () => svg.setAttribute('viewBox', `${vb.x} ${vb.y} ${vb.w} ${vb.h}`);
    const fit = () => {
      const r = container.getBoundingClientRect();
      vb = fitViewBox(fitBox, r.width || 1, r.height || 1);
      apply();
    };
    fit();

    // Screen (client) point -> drawing feet.
    const toFeet = (clientX, clientY) => {
      const p = svg.createSVGPoint();
      p.x = clientX; p.y = clientY;
      const q = p.matrixTransform(svg.getScreenCTM().inverse());
      return { x: q.x, y: q.y };
    };
    const zoomAt = (factor, clientX, clientY) => {
      const r = container.getBoundingClientRect();
      const c = clientX === undefined ? toFeet(r.left + r.width / 2, r.top + r.height / 2) : toFeet(clientX, clientY);
      vb = zoomViewBox(vb, factor, c.x, c.y);
      apply();
    };

    svg.addEventListener('wheel', e => {
      e.preventDefault();
      zoomAt(Math.exp(-e.deltaY * 0.0015), e.clientX, e.clientY);
    }, { passive: false });

    // Drag to pan; two pointers to pinch-zoom. When a drawing tool is set
    // (setTool), a single pointer draws with it instead of panning.
    const pointers = new Map();
    let pinchDist = 0;
    let tool = null, toolPointer = null;
    svg.addEventListener('pointerdown', e => {
      svg.setPointerCapture(e.pointerId);
      if (tool && toolPointer === null && pointers.size === 0) {
        toolPointer = e.pointerId;
        e.preventDefault();
        tool.down && tool.down(toFeet(e.clientX, e.clientY), e);
        return;
      }
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      container.classList.add('dragging');
    });
    svg.addEventListener('pointermove', e => {
      const f = toFeet(e.clientX, e.clientY);
      if (onCursor) onCursor(f);
      if (e.pointerId === toolPointer) { tool && tool.move && tool.move(f, e); return; }
      const prev = pointers.get(e.pointerId);
      if (!prev) return;
      if (pointers.size === 1) {
        const a = toFeet(prev.x, prev.y);
        vb.x -= f.x - a.x; vb.y -= f.y - a.y;
        apply();
      } else if (pointers.size === 2) {
        const [p1, p2] = [...pointers.values()];
        const d = Math.hypot(p1.x - p2.x, p1.y - p2.y);
        if (pinchDist) zoomAt(d / pinchDist, (p1.x + p2.x) / 2, (p1.y + p2.y) / 2);
        pinchDist = d;
      }
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    });
    const release = e => {
      if (e.pointerId === toolPointer) {
        toolPointer = null;
        tool && tool.up && tool.up(toFeet(e.clientX, e.clientY), e);
        return;
      }
      pointers.delete(e.pointerId);
      pinchDist = 0;
      if (!pointers.size) container.classList.remove('dragging');
    };
    svg.addEventListener('pointerup', release);
    svg.addEventListener('pointercancel', release);
    svg.addEventListener('pointerleave', () => onCursor && onCursor(null));

    let resizeTimer;
    window.addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(fit, 150); });

    return {
      svg,
      overlay,
      fit,
      // Frame a box {x, y, w, h} in feet (null = whole drawing); "Fit" returns to it.
      fitTo: box => { fitBox = box || content; fit(); },
      zoomIn: () => zoomAt(1.4),
      zoomOut: () => zoomAt(1 / 1.4),
      setLayer: (name, visible) => container.classList.toggle(`hide-${name}`, !visible),
      setGrid: on => container.classList.toggle('show-grid', on),
      // tool: { down(pt), move(pt), up(pt) } with points in feet, or null to pan.
      setTool: t => { tool = t; toolPointer = null; container.classList.toggle('drawing', !!t); },
    };
  }

  return { formatFeetInches, zoomViewBox, fitViewBox, parseViewBox, mount };
});
