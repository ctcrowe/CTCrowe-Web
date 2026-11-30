const test = require('node:test');
const assert = require('node:assert/strict');
const {
  ITEMS_PER_GAME, genRoomCode, selectItemIndices, pickWinner,
  rankByCloseness, buildJoinUrl, validateItems,
} = require('../ShowerHost/game-logic.js');

// Deterministic "random" source for repeatable tests.
function seeded(seed = 42) {
  let s = seed;
  return () => ((s = (s * 1103515245 + 12345) % 2 ** 31) / 2 ** 31);
}

test('genRoomCode: always 4 uppercase alphanumerics (player page requires exactly 4)', () => {
  const rand = seeded();
  for (let i = 0; i < 1000; i++) assert.match(genRoomCode(rand), /^[A-Z0-9]{4}$/);
  // Edge values of Math.random that broke the old toString(36) approach
  assert.match(genRoomCode(() => 0), /^[A-Z0-9]{4}$/);
  assert.match(genRoomCode(() => 0.9999999), /^[A-Z0-9]{4}$/);
});

test('selectItemIndices: distinct, in range, default count', () => {
  const picked = selectItemIndices(50, undefined, seeded());
  assert.equal(picked.length, ITEMS_PER_GAME);
  assert.equal(new Set(picked).size, picked.length);
  for (const i of picked) assert.ok(Number.isInteger(i) && i >= 0 && i < 50);
});

test('selectItemIndices: pool smaller than count returns whole pool', () => {
  const picked = selectItemIndices(5, 20, seeded());
  assert.deepEqual([...picked].sort((a, b) => a - b), [0, 1, 2, 3, 4]);
});

test('pickWinner: closest without going over wins', () => {
  const players = ['Ann', 'Bob', 'Cat'];
  assert.equal(pickWinner(players, { Ann: 10, Bob: 14, Cat: 16 }, 14.99), 'Bob');
});

test('pickWinner: exact guess wins', () => {
  assert.equal(pickWinner(['Ann', 'Bob'], { Ann: 20, Bob: 19.99 }, 19.99), 'Bob');
});

test('pickWinner: if everyone is over, closest guess wins', () => {
  assert.equal(pickWinner(['Ann', 'Bob'], { Ann: 30, Bob: 25 }, 20), 'Bob');
});

test('pickWinner: tie goes to first player in join order', () => {
  assert.equal(pickWinner(['Ann', 'Bob'], { Ann: 10, Bob: 10 }, 20), 'Ann');
  assert.equal(pickWinner(['Bob', 'Ann'], { Ann: 10, Bob: 10 }, 20), 'Bob');
});

test('pickWinner: missing guess counts as $0 (current behavior)', () => {
  // Ann didn't guess; Bob went over, so Ann's implicit $0 is the only guess not over.
  assert.equal(pickWinner(['Ann', 'Bob'], { Bob: 50 }, 20), 'Ann');
});

test('pickWinner: no players returns null', () => {
  assert.equal(pickWinner([], {}, 10), null);
});

test('rankByCloseness: sorts by absolute distance, does not mutate input', () => {
  const players = ['Ann', 'Bob', 'Cat'];
  assert.deepEqual(rankByCloseness(players, { Ann: 5, Bob: 21, Cat: 15 }, 20), ['Bob', 'Cat', 'Ann']);
  assert.deepEqual(players, ['Ann', 'Bob', 'Cat']);
});

test('buildJoinUrl: strips existing query and encodes params', () => {
  const url = buildJoinUrl('https://ccrowe.com/Shower?old=1', 'AB12', 'https://x.supabase.co', 'k&y=1');
  assert.equal(url, 'https://ccrowe.com/Shower?room=AB12&u=https%3A%2F%2Fx.supabase.co&k=k%26y%3D1');
});

test('validateItems: accepts good items, reports bad ones', () => {
  assert.deepEqual(validateItems([{ emoji: '🦆', name: 'Duck', desc: 'Quack', price: 9.99 }]), []);
  assert.deepEqual(validateItems({}), ['items must be an array']);
  const problems = validateItems([
    { emoji: '🦆', name: 'Duck', desc: 'Quack', price: 0 },
    { emoji: '', name: 'Duck', desc: 'Quack', price: '5' },
  ]);
  assert.ok(problems.some(p => p.includes('"price" must be a positive number')));
  assert.ok(problems.some(p => p.includes('"emoji"')));
  assert.ok(problems.some(p => p.includes('duplicate name')));
});
