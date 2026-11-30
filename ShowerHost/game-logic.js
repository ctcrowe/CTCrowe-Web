// Pure game rules for the Baby Shower "Price Is Right" game.
// No DOM or Supabase access here, so this file can be unit tested in Node.
// In the browser it is loaded with <script src> and exposes window.GameLogic.
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.GameLogic = api;
})(typeof self !== 'undefined' ? self : this, function () {
  const ITEMS_PER_GAME = 20;

  // 4-character room code, uppercase letters/digits.
  function genRoomCode(rand = Math.random) {
    let code = '';
    const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789';
    for (let i = 0; i < 4; i++) code += chars[Math.floor(rand() * chars.length)];
    return code;
  }

  // Pick `count` distinct indices from a pool of `poolSize` (Fisher-Yates shuffle).
  function selectItemIndices(poolSize, count = ITEMS_PER_GAME, rand = Math.random) {
    const indices = Array.from({ length: poolSize }, (_, i) => i);
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }
    return indices.slice(0, Math.min(count, poolSize));
  }

  // Price Is Right rules: the closest guess that is not over the price wins.
  // If everyone went over, the closest guess wins. Players with no guess count as $0.
  // Ties go to whoever comes first in `players` (join order).
  function pickWinner(players, guesses, actualPrice) {
    if (!players || players.length === 0) return null;
    const entries = players.map(p => ({ p, g: guesses[p] ?? 0 }));
    const notOver = entries.filter(e => e.g <= actualPrice);
    if (notOver.length > 0) {
      return notOver.reduce((best, e) => (e.g > best.g ? e : best)).p;
    }
    return entries.reduce((best, e) =>
      Math.abs(e.g - actualPrice) < Math.abs(best.g - actualPrice) ? e : best
    ).p;
  }

  // Players ordered closest-first by absolute distance from the price.
  function rankByCloseness(players, guesses, actualPrice) {
    const dist = p => Math.abs((guesses[p] ?? 0) - actualPrice);
    return [...players].sort((a, b) => dist(a) - dist(b));
  }

  // Player join link with room code and Supabase credentials in the query string.
  function buildJoinUrl(base, roomId, supabaseUrl, supabaseKey) {
    const clean = String(base).split('?')[0];
    return clean
      + '?room=' + encodeURIComponent(roomId)
      + '&u=' + encodeURIComponent(supabaseUrl)
      + '&k=' + encodeURIComponent(supabaseKey);
  }

  // Returns a list of human-readable problems with an items.json array (empty = valid).
  function validateItems(items) {
    if (!Array.isArray(items)) return ['items must be an array'];
    const problems = [];
    const names = new Set();
    items.forEach((item, i) => {
      const where = `item ${i}${item && item.name ? ` ("${item.name}")` : ''}`;
      if (!item || typeof item !== 'object') { problems.push(`${where}: not an object`); return; }
      for (const field of ['emoji', 'name', 'desc']) {
        if (typeof item[field] !== 'string' || item[field].trim() === '') {
          problems.push(`${where}: "${field}" must be a non-empty string`);
        }
      }
      if (typeof item.price !== 'number' || !Number.isFinite(item.price) || item.price <= 0) {
        problems.push(`${where}: "price" must be a positive number`);
      }
      if (typeof item.name === 'string') {
        if (names.has(item.name)) problems.push(`${where}: duplicate name`);
        names.add(item.name);
      }
    });
    return problems;
  }

  return { ITEMS_PER_GAME, genRoomCode, selectItemIndices, pickWinner, rankByCloseness, buildJoinUrl, validateItems };
});
