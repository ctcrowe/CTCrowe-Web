// Site-wide checks: JSON data is valid, HTML pages have no broken local links,
// and every script a page runs (inline or local file) parses.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { validateItems, ITEMS_PER_GAME } = require('../ShowerHost/game-logic.js');

const ROOT = path.join(__dirname, '..');
const SKIP_DIRS = new Set(['.git', 'node_modules', '.github']);

function walk(dir, out = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (SKIP_DIRS.has(entry.name)) continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) walk(full, out);
    else out.push(full);
  }
  return out;
}

const files = walk(ROOT);
const rel = f => path.relative(ROOT, f).split(path.sep).join('/');
const htmlFiles = files.filter(f => f.endsWith('.html'));
const jsonFiles = files.filter(f => f.endsWith('.json') && !rel(f).startsWith('package'));

test('all JSON files parse', () => {
  for (const f of jsonFiles) {
    assert.doesNotThrow(() => JSON.parse(fs.readFileSync(f, 'utf8')), `${rel(f)} is not valid JSON`);
  }
});

test('ShowerHost/items.json is a valid item pool', () => {
  const items = JSON.parse(fs.readFileSync(path.join(ROOT, 'ShowerHost/items.json'), 'utf8'));
  assert.deepEqual(validateItems(items), []);
  assert.ok(items.length >= ITEMS_PER_GAME, `need at least ${ITEMS_PER_GAME} items, found ${items.length}`);
});

test('ShowerHost/config.json has required keys and no placeholders', () => {
  const cfg = JSON.parse(fs.readFileSync(path.join(ROOT, 'ShowerHost/config.json'), 'utf8'));
  assert.match(cfg.supabase_url, /^https:\/\/[a-z0-9]+\.supabase\.co$/);
  assert.ok(cfg.supabase_key && !cfg.supabase_key.includes('YOUR_'), 'supabase_key missing or placeholder');
  // Only the publishable (public) key belongs in a public repo, never a secret/service key.
  assert.ok(!/^sb_secret_/.test(cfg.supabase_key), 'config.json contains a Supabase SECRET key');
  assert.ok(cfg.player_url, 'player_url missing');
});

function localRefs(html) {
  const refs = [];
  const re = /\b(?:src|href)\s*=\s*["']([^"']+)["']/gi;
  let m;
  while ((m = re.exec(html))) {
    const url = m[1].trim();
    if (/^(?:[a-z]+:|\/\/|#|\$\{)/i.test(url)) continue; // external, anchors, template strings
    refs.push(url.split(/[?#]/)[0]);
  }
  return refs;
}

for (const page of htmlFiles) {
  const html = fs.readFileSync(page, 'utf8').replace(/<!--[\s\S]*?-->/g, '');

  test(`${rel(page)}: local links and assets exist`, () => {
    const missing = localRefs(html).filter(ref => {
      const target = ref.startsWith('/') ? path.join(ROOT, ref) : path.join(path.dirname(page), ref);
      return !fs.existsSync(target);
    });
    assert.deepEqual(missing, [], `broken references in ${rel(page)}`);
  });

  test(`${rel(page)}: links point at files, not folders`, () => {
    // A link to a folder ("house/", "../") works on GitHub Pages but shows a
    // directory listing when the site is opened from disk. Link to index.html instead.
    const folders = localRefs(html).filter(ref => {
      const target = ref.startsWith('/') ? path.join(ROOT, ref) : path.join(path.dirname(page), ref);
      return ref === '' || (fs.existsSync(target) && fs.statSync(target).isDirectory());
    });
    assert.deepEqual(folders, [], `link to the folder's index.html instead`);
  });

  test(`${rel(page)}: scripts parse`, () => {
    const inline = [...html.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/gi)].map(m => m[1]);
    inline.forEach((code, i) => {
      assert.doesNotThrow(() => new vm.Script(code, { filename: `${rel(page)}#script${i}` }),
        `inline script ${i} in ${rel(page)} has a syntax error`);
    });
    for (const [, src] of html.matchAll(/<script[^>]*\bsrc=["']([^"']+)["']/gi)) {
      if (/^(?:[a-z]+:|\/\/)/i.test(src)) continue;
      const file = path.join(path.dirname(page), src.split('?')[0]);
      if (!fs.existsSync(file)) continue; // reported by the links test
      assert.doesNotThrow(() => new vm.Script(fs.readFileSync(file, 'utf8'), { filename: rel(file) }),
        `${rel(file)} has a syntax error`);
    }
  });
}

test('the hidden attribute always hides elements (components set their own display)', () => {
  const css = fs.readFileSync(path.join(ROOT, 'css', 'home.css'), 'utf8');
  assert.match(css, /\[hidden\]\s*\{\s*display:\s*none\s*!important;?\s*\}/);
});
