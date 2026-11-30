// Copies house/1603-parker-existing.svg into house/index.html between the
// PLAN-SVG markers, so the page works when opened straight from disk (no server).
// Run after regenerating the SVG:  node tools/embed-plan.js
// Exported helpers are used by tests to check the embedded copy is current.
const fs = require('node:fs');
const path = require('node:path');

const ROOT = path.join(__dirname, '..');
const SVG_FILE = path.join(ROOT, 'house', '1603-parker-existing.svg');
const HTML_FILE = path.join(ROOT, 'house', 'index.html');
const MARKERS = /(<!-- PLAN-SVG:START[^>]*-->)[\s\S]*?(<!-- PLAN-SVG:END -->)/;

// SVG markup ready to inline in HTML: no XML declaration, LF line endings.
function inlineSvg(svgText) {
  return svgText.replace(/\r\n/g, '\n').replace(/^<\?xml[^>]*>\s*/, '').trim();
}

function embeddedSvg(htmlText) {
  const m = htmlText.replace(/\r\n/g, '\n').match(MARKERS);
  if (!m) return null;
  return m[0].slice(m[1].length, m[0].length - m[2].length).trim();
}

function embed() {
  const html = fs.readFileSync(HTML_FILE, 'utf8').replace(/\r\n/g, '\n');
  if (!MARKERS.test(html)) throw new Error('PLAN-SVG markers not found in house/index.html');
  const svg = inlineSvg(fs.readFileSync(SVG_FILE, 'utf8'));
  fs.writeFileSync(HTML_FILE, html.replace(MARKERS, (_, start, end) => `${start}\n${svg}\n${end}`));
  console.log(`embedded ${svg.length} characters of SVG into house/index.html`);
}

if (require.main === module) embed();
module.exports = { inlineSvg, embeddedSvg, SVG_FILE, HTML_FILE };
