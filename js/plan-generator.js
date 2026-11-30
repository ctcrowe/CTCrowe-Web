// Generative floor-plan pattern for the home page hero.
// Recursively splits a rectangle into "rooms" from a seed, then draws the walls
// with door gaps. The geometry functions are pure, so they're unit tested in Node.
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.PlanGenerator = api;
})(typeof self !== 'undefined' ? self : this, function () {
  // Small seeded PRNG (mulberry32): same seed → same plan.
  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  // Returns { rooms: [{x,y,w,h}], walls: [{x1,y1,x2,y2,depth}] } in the given bounds.
  // Each wall is an interior split line, listed in the order it was generated.
  function subdivide(width, height, seed, opts = {}) {
    const minRoom = opts.minRoom ?? 90;   // don't split rooms smaller than this (px)
    const maxDepth = opts.maxDepth ?? 7;
    const rand = rng(seed);
    const rooms = [];
    const walls = [];
    const queue = [{ x: 0, y: 0, w: width, h: height, depth: 0 }];

    while (queue.length) {
      const r = queue.shift();
      const canSplitV = r.w >= minRoom * 2;
      const canSplitH = r.h >= minRoom * 2;
      const stop = r.depth >= maxDepth || (!canSplitV && !canSplitH) || (r.depth > 2 && rand() < 0.18);
      if (stop) { rooms.push({ x: r.x, y: r.y, w: r.w, h: r.h }); continue; }

      // Split across the longer side, so rooms stay roughly proportional.
      const vertical = canSplitV && (!canSplitH || r.w > r.h * (0.8 + rand() * 0.4));
      const t = 0.3 + rand() * 0.4;
      if (vertical) {
        const cut = Math.round(Math.min(Math.max(r.w * t, minRoom), r.w - minRoom));
        walls.push({ x1: r.x + cut, y1: r.y, x2: r.x + cut, y2: r.y + r.h, depth: r.depth });
        queue.push({ x: r.x, y: r.y, w: cut, h: r.h, depth: r.depth + 1 });
        queue.push({ x: r.x + cut, y: r.y, w: r.w - cut, h: r.h, depth: r.depth + 1 });
      } else {
        const cut = Math.round(Math.min(Math.max(r.h * t, minRoom), r.h - minRoom));
        walls.push({ x1: r.x, y1: r.y + cut, x2: r.x + r.w, y2: r.y + cut, depth: r.depth });
        queue.push({ x: r.x, y: r.y, w: r.w, h: cut, depth: r.depth + 1 });
        queue.push({ x: r.x, y: r.y + cut, w: r.w, h: r.h - cut, depth: r.depth + 1 });
      }
    }
    return { rooms, walls };
  }

  // Draws the plan onto a canvas, animating wall by wall unless reduced motion is on.
  function draw(canvas, seed, { color = '#000', animate = true } = {}) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const { width, height } = canvas.getBoundingClientRect();
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.strokeStyle = color;
    ctx.lineCap = 'square';

    const { walls } = subdivide(width, height, seed, { minRoom: Math.max(70, width / 14) });
    const doorRand = rng(seed ^ 0x9e3779b9);
    const door = 26;

    const drawWall = w => {
      ctx.lineWidth = w.depth < 2 ? 3 : w.depth < 4 ? 2 : 1.25;
      const len = Math.hypot(w.x2 - w.x1, w.y2 - w.y1);
      ctx.beginPath();
      if (len > door * 3) {
        // Leave a door opening somewhere along the wall.
        const at = (0.2 + doorRand() * 0.6) * len;
        const ux = (w.x2 - w.x1) / len, uy = (w.y2 - w.y1) / len;
        ctx.moveTo(w.x1, w.y1);
        ctx.lineTo(w.x1 + ux * at, w.y1 + uy * at);
        ctx.moveTo(w.x1 + ux * (at + door), w.y1 + uy * (at + door));
        ctx.lineTo(w.x2, w.y2);
      } else {
        ctx.moveTo(w.x1, w.y1);
        ctx.lineTo(w.x2, w.y2);
      }
      ctx.stroke();
    };

    if (canvas._planTimer) cancelAnimationFrame(canvas._planTimer);
    if (!animate) { walls.forEach(drawWall); return; }
    let i = 0;
    const step = () => {
      const perFrame = Math.max(1, Math.ceil(walls.length / 60)); // ~1s total
      for (let n = 0; n < perFrame && i < walls.length; n++) drawWall(walls[i++]);
      if (i < walls.length) canvas._planTimer = requestAnimationFrame(step);
    };
    step();
  }

  return { rng, subdivide, draw };
});
