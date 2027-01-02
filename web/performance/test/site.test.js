import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { after, before, test } from 'node:test';
import { CODE, chartBars, chartsPage, codeOf, generation, gpuName, isPossible, pairs, quality, rdnaName, readReport, readResult, summarize, tablePage } from '../lib.js';
import { createSite, openDatabase } from '../server.js';

const result = (more = {}) => ({ v: 2, ticket: 'x'.repeat(40), id: randomUUID(), build: '0.2.2', os: 'linux', gpu: '747e:ff', driver: 'Mesa 26.3.2', preset: 'K', speed: 'exact',
  render: [1706, 960], output: [2560, 1440], frames: 600, median: 1.56, worst: 1.71, ...more });
let clock = Date.UTC(2026, 11, 28, 12), db, server, base;
before(async () => {
  db = openDatabase(':memory:');
  server = createSite(db, { now: () => clock });
  await new Promise((done) => server.listen(0, '127.0.0.1', done));
  base = `http://127.0.0.1:${server.address().port}`;
});
after(() => { server.close(); server.closeAllConnections(); });
const send = (path, body, address = '10.0.0.1') => fetch(base + path, { method: 'POST', headers: { 'content-type': 'application/json', 'cf-connecting-ip': address },
  body: typeof body === 'string' ? body : JSON.stringify(body) });
const ticket = async (address) => (await (await send('/api/start', {}, address)).json()).ticket;
// The lists as lines: card, resolution, model, then the rest, as "RX 7700 XT | 2560×1440 | K | Linux | 1.50 Quality".
const table = (text) => { const title = text.match(/<h1>DLSS times on ([^<]+)</)[1], plain = (v) => v.replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim();
  return text.split('<section class="card">').flatMap((part) => [...part.matchAll(/<tr class="[^"]*"><td class="size">.*?<\/tr>/g)].map(([row]) =>
    [part.match(/^<h2><a [^>]*>([^<]+)</)?.[1] ?? title, ...[...row.matchAll(/<t([dh])[^>]*>(.*?)<\/t\1>/g)].map((m) => plain(m[2])).filter(Boolean)].join(' | '))); };
const share = async (body, address) => { const own = await ticket(address); clock += 10_000; return send('/api/results', { ...body, ticket: own }, address); }; // as the plugin does

test('the code comes from the ID, always the same way', () => {
  assert.equal(codeOf('00000000-0000-4000-8000-000000000000'), codeOf('00000000-0000-4000-8000-000000000000'));
  for (let i = 0; i < 200; ++i) assert.match(codeOf(randomUUID()), CODE);
});
test('only exact results are accepted', () => {
  assert.ok(readResult(result()));
  for (const wrong of [{ gpu: '<b>' }, { gpu: '747E:FF' }, { driver: 'Mesa 26 <script>' }, { driver: 'NVIDIA 600' }, { build: '' }, { build: 'a'.repeat(41) },
    { preset: '__proto__' }, { preset: 'Z' }, { speed: 'x' }, { os: 'mac' }, { render: [1706] }, { render: [3000, 960] }, { output: ['2560', 1440] }, { frames: 5 },
    { median: '1.5' }, { median: NaN }, { median: 0 }, { worst: 1 }, { phase: 'later' }, { id: 'x' }, { id: '00000000-0000-1000-8000-000000000000' }, { v: 1 }, { ticket: undefined }, { ticket: 'short' }, { ticket: '<'.repeat(40) }, { more: 1 }])
    assert.equal(readResult({ ...result(), ...wrong }), null, JSON.stringify(wrong));
  for (const wrong of [null, [], 'x', 1, {}]) assert.equal(readResult(wrong), null);
});
const STAGES = { prepare: 0, input: 160, external_network_wait: 1100, reconstruction: 300 };
test('stages: optional, known names, and they add up to the time', () => {
  const staged = (stages, more) => readResult(result({ v: 3, stages, ...more }));
  assert.equal(readResult(result()).stages, null);
  assert.deepEqual(JSON.parse(staged(STAGES).stages), STAGES);
  assert.deepEqual(Object.keys(JSON.parse(staged(STAGES).stages)), Object.keys(STAGES), 'in the order they ran');
  for (const wrong of [null, [], {}, 'x', { input: 1560 }, { ...STAGES, other: 1 }, { ...STAGES, input: 160.5 }, { ...STAGES, input: -1 }, { ...STAGES, input: '160' }, { ...STAGES, input: 900 }, { ...STAGES, __proto__x: 1 }])
    assert.equal(staged(wrong), null, JSON.stringify(wrong));
  assert.equal(readResult(result({ v: 3 })), null); assert.equal(readResult(result({ stages: STAGES })), null);
});
test('stages are on the card page and the report, and an older database gets the column', async () => {
  const at = '10.3.0.1', mine = result({ v: 3, stages: STAGES }), code = codeOf(mine.id);
  assert.equal((await share(mine, at)).status, 200);
  clock += 61_000;
  for (const path of [`/?gpu=${encodeURIComponent(gpuName('747e:ff'))}`, `/${code}`]) {
    const text = await (await fetch(base + path)).text();
    assert.match(text, /<th scope="row">Network<\/th><td class="n">1100 µs<\/td><td class="n">71%<\/td>/, path);
    assert.ok(!text.includes('Prepare</th>'), 'nothing for a stage without time');
  }
  await send('/api/delete', { id: mine.id }, at);
  const folder = mkdtempSync(join(tmpdir(), 'd4r-old-')), file = join(folder, 'results.sqlite');
  try {
    const old = new DatabaseSync(file);
    old.exec(`CREATE TABLE results (code TEXT NOT NULL, build TEXT NOT NULL, os TEXT NOT NULL, gpu TEXT NOT NULL, driver TEXT NOT NULL, preset TEXT NOT NULL, speed TEXT NOT NULL,
      rw INTEGER NOT NULL, rh INTEGER NOT NULL, ow INTEGER NOT NULL, oh INTEGER NOT NULL, phase TEXT NOT NULL, frames INTEGER NOT NULL, median REAL NOT NULL, worst REAL NOT NULL, day TEXT NOT NULL,
      PRIMARY KEY (code, build, os, gpu, preset, speed, rw, rh, ow, oh, phase)) STRICT, WITHOUT ROWID;
      INSERT INTO results VALUES ('a', '0.2.2', 'linux', '747e:ff', 'Mesa 26', 'K', 'exact', 1706, 960, 2560, 1440, 'start', 600, 1.5, 1.6, '2026-12-28')`);
    old.close();
    for (let i = 0; i < 2; ++i) { const now = openDatabase(file); assert.deepEqual({ ...now.prepare('SELECT median, stages FROM results').get() }, { median: 1.5, stages: null }); now.close(); }
  } finally { rmSync(folder, { recursive: true }); }
});
test('names and modes', () => {
  assert.equal(gpuName('747e:ff'), 'AMD Radeon RX 7700 XT');
  assert.equal(gpuName('ffff:00'), 'AMD GPU ffff:00');
  assert.equal(quality({ ow: 2560, rw: 1706 }), 'Quality');
  assert.equal(quality({ ow: 2560, rw: 2560 }), 'DLAA');
});
test('a row starts with one person, who has one vote with their newest result', () => {
  const row = (code, median, more) => ({ ...readResult(result({ median, worst: 9 })), code, day: '2026-12-28', ...more });
  const only = (rows) => { const groups = [...summarize(rows).values()]; assert.equal(groups.length, 1); return groups[0]; };
  const one = only([row('a', 1.5)]);
  assert.deepEqual([one.people, one.typical, one.low, one.high], [1, 1.5, 1.5, 1.5]);
  const five = only([1, 1.1, 1.2, 1.3, 1.4].map((median, i) => row('p' + i, median)));
  assert.equal(five.people, 5);
  for (const [name, want] of [['typical', 1.2], ['low', 1.1], ['high', 1.3]]) assert.ok(Math.abs(five[name] - want) < 1e-9, name);
  const updated = only([row('a', 2, { build: '0.2.10' }), row('a', 3, { build: '0.2.9' }), row('b', 4)]);
  assert.deepEqual([updated.people, updated.typical], [2, 3], 'versions share a row; 0.2.10 is newer than 0.2.9');
  assert.equal(only([row('a', 2, { build: '0.2.10' }), row('a', 3, { build: '0.2.9', day: '2026-12-29' })]).typical, 3, 'went back to an older version');
  assert.equal(summarize([row('a', 1), row('b', 1, { os: 'windows' }), row('c', 1, { gpu: '7550:c0' }), row('d', 1, { preset: 'M' })]).size, 4);
});
test('a report says when a card is slower than others like it', () => {
  const rows = [1, 1, 1, 1, 1, 1.4].map((median, i) => ({ ...readResult(result({ median, worst: 9 })), code: 'p' + i, day: '2026-12-28' })), groups = summarize(rows);
  assert.deepEqual(readReport([rows[5]], groups)[0].notes, ['slower-than-card']); assert.deepEqual(readReport([rows[0]], groups)[0].notes, []);
  assert.equal(readReport([rows[0]], summarize([rows[0]]))[0].typical, null, 'nobody to compare with');
});
test('sending, reading and deleting', async () => {
  const mine = result(), code = codeOf(mine.id);
  assert.equal((await fetch(`${base}/${code}`)).status, 404);
  assert.deepEqual(await (await share(mine)).json(), { report: code });
  await share({ ...mine, median: 1.6 }); // again: replaces, never adds
  const page = await fetch(`${base}/${code}`), text = await page.text();
  assert.equal(page.status, 200);
  assert.equal(page.headers.get('x-robots-tag'), 'noindex');
  assert.match(page.headers.get('content-security-policy'), /default-src 'none'/);
  assert.match(text, />1\.60</); assert.match(text, /RX 7700 XT <small>d4r 0\.2\.2, Linux, Mesa 26\.3\.2</);
  assert.ok(!text.includes(mine.id));
  assert.ok(!JSON.stringify(db.prepare('SELECT * FROM results').all()).includes(mine.id), 'the ID is not stored');
  assert.ok(!(await (await fetch(base)).text()).includes(code), 'the public table names no report');
  assert.equal((await send('/api/delete', { id: code })).status, 400, 'the link cannot delete');
  assert.deepEqual(await (await send('/api/delete', { id: mine.id })).json(), { deleted: 1 });
  assert.equal((await fetch(`${base}/${code}`)).status, 404);
});
test('a result needs a ticket, time to measure, and one person', async () => {
  const at = '10.2.0.1', mine = result(), status = async (body) => (await send('/api/results', body, at)).status;
  assert.equal(await status(mine), 409, 'a made-up ticket');
  const own = await ticket(at);
  assert.equal(await status({ ...mine, ticket: own }), 409, 'too soon');
  clock += 9_900; assert.equal(await status({ ...mine, ticket: own }), 409, 'still too soon');
  clock += 100;
  const [time, random, signature] = own.split('.');
  assert.equal(await status({ ...mine, ticket: `${(parseInt(time, 36) - 5000).toString(36)}.${random}.${signature}` }), 409, 'a changed time');
  assert.equal(await status({ ...mine, ticket: `${time}.${random}.${'A'.repeat(signature.length)}` }), 409, 'a wrong signature');
  assert.equal(await status({ ...mine, ticket: own }), 200);
  assert.equal(await status({ ...mine, ticket: own }), 409, 'the same again');
  assert.equal(await status({ ...mine, ticket: own, preset: 'RR_F' }), 200, 'another model of the same press');
  assert.equal(await status({ ...result({ preset: 'M' }), ticket: own }), 409, 'another person');
  const late = await ticket(at); clock += 180_001;
  assert.equal(await status({ ...mine, ticket: late }), 409, 'too late');
  await send('/api/delete', { id: mine.id }, at);
});
test('only cards and models d4r runs', async () => {
  for (const [gpu, want] of [['747e:ff', 3], ['744c:c8', 3], ['150e:c1', 3], ['73df:c1', 2], ['163f:ae', 2], ['7550:c0', 4], ['7590:c0', 4], ['731f:c1', 0], ['74a1:00', 0], ['1234:00', 0]])
    assert.equal(generation(gpu), want, gpu);
  assert.deepEqual([gpuName('163f:ae'), gpuName('1681:01'), gpuName('1114:c1')], ['Steam Deck LCD', 'AMD Radeon 660M / 680M', 'AMD Radeon 840M / 860M']);
  const windows = { os: 'windows', driver: 'AMD 32.0.32031.1' }, fast = { speed: 'fast' }, rdna4 = { gpu: '7550:c0' };
  const possible = (more) => isPossible(readResult(result(more)));
  for (const real of [{}, windows, { ...fast, preset: 'RR_F' }, { ...fast, ...windows, ...rdna4 }, { ...fast, ...rdna4, preset: 'M' }, { ...fast, ...rdna4, ...windows, preset: 'L' },
    { preset: 'E' }, { preset: 'RR_D' }, { gpu: '73df:c1' }, { gpu: '1435:ae' }]) assert.ok(possible(real), JSON.stringify(real));
  for (const wrong of [{ gpu: '1234:00' }, { gpu: '731f:c1' }, { gpu: '7550:99' }, { gpu: '7555:00' }, fast, { ...fast, ...rdna4 }, { ...fast, ...windows }, { ...fast, preset: 'M' },
    { ...fast, preset: 'E' }, { ...fast, preset: 'RR_E' }, { ...windows, driver: 'Mesa 26.3.2' }]) assert.ok(!possible(wrong), JSON.stringify(wrong));
  assert.equal((await share(result(fast), '10.2.0.2')).status, 422);
});
test('the owner can take a report out of the public table', async () => {
  const folder = mkdtempSync(join(tmpdir(), 'd4r-site-')), file = join(folder, 'results.sqlite');
  const admin = (...words) => execFileSync(process.execPath, ['admin.js', ...words], { cwd: new URL('..', import.meta.url), env: { ...process.env, DATABASE: file }, encoding: 'utf8', stdio: 'pipe' });
  const other = openDatabase(file), site = createSite(other, { now: () => clock });
  await new Promise((done) => site.listen(0, '127.0.0.1', done));
  const at = `http://127.0.0.1:${site.address().port}`, post = async (path, body) => (await fetch(at + path, { method: 'POST', body: JSON.stringify(body) })).json();
  const look = async () => { clock += 61_000; return (await fetch(at)).text(); };
  try {
    const mine = result({ median: 1.234 }), code = codeOf(mine.id), own = (await post('/api/start', {})).ticket;
    clock += 10_000; assert.deepEqual(await post('/api/results', { ...mine, ticket: own }), { report: code });
    assert.match(await look(), /<b>1\.23</);
    assert.match(admin('list', '7700 xt'), new RegExp(`${code}  public .*1\\.234 ms`)); assert.match(admin('list', 'nothing like it'), /nothing found/);
    admin('hide', `https://d4r.ayois.gay/${code}`);
    assert.match(await look(), /Nobody has shared/); assert.match(admin('list'), /hidden/);
    assert.match(await (await fetch(`${at}/${code}`)).text(), /Hidden from the public table/);
    admin('show', code); assert.match(await look(), /<b>1\.23</);
    assert.throws(() => admin('hide', 'no-such-code')); assert.throws(() => admin('drop'));
    admin('hide', code); await post('/api/delete', { id: mine.id });
    assert.equal(other.prepare('SELECT COUNT(*) AS n FROM hidden').get().n, 0, 'deleting forgets that too');
  } finally { site.close(); site.closeAllConnections(); other.close(); rmSync(folder, { recursive: true }); }
});
test('bad requests', async () => {
  assert.equal((await send('/api/results', '{', '10.0.0.2')).status, 400);
  assert.equal((await send('/api/results', 'x'.repeat(3000), '10.0.0.2')).status, 413);
  assert.equal((await send('/api/results', result({ gpu: '<b>' }), '10.0.0.2')).status, 400);
  assert.equal((await fetch(`${base}/api/results`)).status, 405); assert.equal((await fetch(`${base}/api/start`)).status, 405);
  assert.equal((await fetch(base, { method: 'PUT' })).status, 405);
  for (const path of ['/../server.js', '/server.js', '/results.sqlite', '/%2e%2e/etc/passwd', '/.env', '/@fs/etc/passwd']) assert.equal((await fetch(base + path)).status, 404, path);
  const page = await (await fetch(`${base}/?gpu=%3Cscript%3E&model=%22%3E`)).text();
  assert.ok(!page.includes('<script'));
});
test('pages are quick to come back, reports are never kept', async () => {
  const list = await fetch(base), text = await list.text(), style = text.match(/<style>([^]*?)<\/style>/)[1];
  assert.ok(list.headers.get('content-security-policy').includes(`style-src 'sha256-${createHash('sha256').update(style).digest('base64')}'`), 'the page allows its own style only');
  assert.equal(list.headers.get('cache-control'), 'public, max-age=60'); assert.equal((await fetch(`${base}/no-such-page`)).headers.get('cache-control'), 'no-store');
  const mine = result(), code = codeOf(mine.id); await share(mine, '10.7.0.1');
  assert.equal((await fetch(`${base}/${code}`)).headers.get('cache-control'), 'no-store');
  await send('/api/delete', { id: mine.id }, '10.7.0.1');
  const rules = await fetch(base + JSON.parse(list.headers.get('speculation-rules')));
  assert.equal(rules.headers.get('content-type'), 'application/speculationrules+json'); assert.ok((await rules.json()).prerender);
});
test('limits per address', async () => {
  const statuses = [];
  for (let i = 0; i < 6; ++i) statuses.push((await share(result(), '2001:db8:1:2::' + i)).status);
  assert.deepEqual(statuses, [200, 200, 200, 200, 200, 429], 'five new reports a day per household');
  for (let i = 0; i < 40; ++i) await send('/api/results', '{', '10.0.0.9');
  assert.equal((await send('/api/results', result(), '10.0.0.9')).status, 429);
  clock += 86_400_000;
  assert.equal((await share(result(), '10.0.0.9')).status, 200);
});
test('the table counts people up and measures again', async () => {
  db.exec('DELETE FROM results'); clock += 86_400_000;
  assert.match(await (await fetch(base)).text(), /Nobody has shared/);
  const look = async () => { clock += 61_000; return (await fetch(base)).text(); };
  await share(result({ median: 1.5 }), '10.1.0.1');
  let text = await look();
  assert.deepEqual(table(text), ['RX 7700 XT | 2560×1440 | K DLSS 4 | Linux | 1.50 Quality']); assert.match(text, /<a href="\/\?model=K">K \(DLSS 4\)</);
  await share(result({ median: 1.6, build: '0.2.3' }), '10.1.0.2');
  text = await look();
  assert.deepEqual(table(text), ['RX 7700 XT | 2560×1440 | K DLSS 4 | Linux | 1.55 Quality']);
  assert.deepEqual(table(await (await fetch(`${base}/?gpu=AMD+Radeon+RX+7700+XT`)).text()), ['RX 7700 XT | 2560×1440 | K DLSS 4 | Quality from 1706×960 | Linux | 1.55 1.52–1.58, 2 people'], 'a card alone says more');
  assert.match(await (await fetch(`${base}/?model=M`)).text(), /Nothing matches/);
  await share(result({ gpu: '7550:c0' }), '10.1.0.3'); await share(result({ gpu: '150e:c1' }), '10.1.0.4'); clock += 61_000;
  const names = async (query) => [...new Set(table(await (await fetch(`${base}/${query}`)).text()).map((line) => line.split(' | ')[0]))];
  assert.equal((await names('')).length, 3); assert.equal((await names('?rdna=%3Cb%3E')).length, 3);
  assert.deepEqual([await names('?rdna=RDNA+3'), await names('?rdna=RDNA+4'), (await names('?rdna=RDNA+3.5')).length], [['RX 7700 XT'], ['RX 9070 XT'], 1]);
  assert.deepEqual(await names('?rdna=RDNA+4&gpu=AMD+Radeon+RX+7700+XT'), []);
  const both = await (await fetch(`${base}/?rdna=RDNA+3&gpu=AMD+Radeon+RX+7700+XT`)).text(); // a menu keeps what the others say
  assert.match(both, /href="\/\?rdna=RDNA\+3&amp;gpu=AMD\+Radeon\+RX\+7700\+XT&amp;model=K"/);
  assert.match(await (await fetch(`${base}/charts?rdna=RDNA+3&gpu=AMD+Radeon+RX+7700+XT`)).text(), /href="\/charts\?gpu=AMD\+Radeon\+RX\+7700\+XT">All</);
  assert.match(both, /href="\/\?rdna=RDNA\+3">All cards</, 'the way back keeps the rest');
  assert.match(await (await fetch(`${base}/?rdna=RDNA+3&os=linux`)).text(), /href="\/\?os=linux">All cards<[^]*href="\/\?os=linux&amp;rdna=RDNA\+3" aria-current="true">RDNA 3</);
  await share(result({ os: 'windows', driver: 'AMD 32.0.32031.1' }), '10.1.0.5'); clock += 61_000;
  assert.deepEqual([(await names('')).length, (await names('?os=linux')).length, await names('?os=windows'), (await names('?os=mac')).length], [3, 3, ['RX 7700 XT'], 3]);
  assert.deepEqual(await names('?res=2560x1440&mode=Quality'), ['RX 9070 XT', '890M', 'RX 7700 XT'], 'the newest cards first');
  assert.deepEqual(['73df:c1', '15bf:c4', '1586:c1', '7590:c0'].map(rdnaName), ['RDNA 2', 'RDNA 3', 'RDNA 3.5', 'RDNA 4']);
});
test('the chart: one bar per card next to NVIDIA', async () => {
  const row = (code, median, more) => ({ ...readResult(result({ render: [1280, 720], median, worst: 9, ...more })), code, day: '2026-12-28' });
  const windows = { os: 'windows', driver: 'AMD 32.0.32031.1' }, none = { os: '', rdna: '', gpu: '', model: '', res: '', mode: '' };
  const all = [...summarize([row('a', 1.4), row('b', 1.6), row('c', 1.9, windows), row('d', 0.9, { gpu: '7550:c0', ...windows }), row('d', 0.8, { gpu: '7550:c0', ...windows, speed: 'fast' }),
    row('e', 1.7, { render: [1705, 960] }), row('f', 1.9, { render: [1706, 960] }), row('g', 5, { preset: 'M' }), row('h', 9, { preset: 'RR_F' })]).values()];
  const bars = (more) => chartBars(all, { ...none, ...more }), own = (found) => found.bars.filter((b) => !b.nvidia).map((b) => [b.name, b.more, +b.time.toFixed(3), b.people]);
  const first = bars({});
  assert.deepEqual([first.preset, first.size, first.mode, first.nvidia], ['K', '2560x1440', 'Performance', 10]);
  assert.deepEqual(own(first), [['RX 9070 XT', 'Windows, fast', 0.8, 1], ['RX 9070 XT', 'Windows', 0.9, 1], ['RX 7700 XT', 'Linux', 1.5, 2], ['RX 7700 XT', 'Windows', 1.9, 1]]);
  assert.deepEqual(first.bars.map((b) => b.time), first.bars.map((b) => b.time).sort((a, b) => a - b), 'fastest first');
  assert.equal(first.bars.find((b) => b.name === 'RTX 5070').time, 1.02); assert.equal(bars({ model: 'L', res: '3840x2160' }).bars.find((b) => b.name === 'RTX 3060').time, 13.81);
  assert.equal(bars({ model: 'M' }).bars.find((b) => b.name === 'RTX 4090').time, 0.64);
  const inQuality = bars({ mode: 'Quality' });
  assert.deepEqual([own(inQuality).filter((b) => b[1] === 'Linux'), inQuality.nvidia], [[['RX 7700 XT', 'Linux', 1.8, 2]], 0], '1705 and 1706 wide are one mode, and NVIDIA has none of it');
  assert.deepEqual(inQuality.bars.map((b) => b.mode), ['Performance', 'Performance', '', 'Performance'], 'K in another mode says so');
  assert.equal(own(bars({ mode: 'Quality', model: 'M' })).length, 0, 'M and L only in the same mode');
  assert.equal(own(bars({ gpu: 'AMD Radeon RX 9070 XT' })).length, 2); assert.equal(own(bars({ rdna: 'RDNA 3', os: 'linux' })).length, 1);
  db.exec('DELETE FROM results'); clock += 86_400_000;
  await share(result({ render: [1280, 720], median: 1.25 }), '10.4.0.1'); clock += 61_000;
  const page = async (query) => (await fetch(`${base}/${query}`)).text(), text = await page('charts');
  assert.match(text, /<h2>2560×1440, Performance</); assert.match(text, /RX 7700 XT, K: 1\.25 ms \(Linux, 1 person\)/); assert.equal(text.match(/\(NVIDIA\)/g).length, 30); assert.ok(!text.includes('style="'));
  assert.match(await page('charts?res=3840x2160'), /No Radeon times for this yet/);
  await share(result({ median: 1.35 }), '10.4.0.2'); clock += 61_000;
  assert.match(await page('charts?mode=Quality'), /RX 7700 XT, K: 1\.35 ms[^]*NVIDIA only publishes Performance mode/);
  assert.equal((await page('charts?res=%3Cb%3E&mode=x&model=RR_F')).match(/\(NVIDIA\)/g).length, 30, 'an unknown filter is no filter');
  assert.ok(!(await page('')).includes('RTX'), 'NVIDIA is only in the charts'); assert.ok(!(await page('')).includes('style="'));
  assert.match(await page('charts?os=linux'), /href="\/charts\?os=linux&amp;model=M&amp;res=2560x1440&amp;mode=Performance">M \(DLSS 4\.5\)</);
  db.exec('DELETE FROM results'); clock += 61_000; assert.match(await page('charts'), /No Radeon times[^]*DLSS guide/);
});
const pages = () => {
  const row = (code, median, more) => ({ ...readResult(result({ median, worst: 90, ...more })), code, day: '2026-12-28' }), none = { os: '', rdna: '', gpu: '', model: '', res: '', mode: '', d4r: '' };
  return { row, show: (rows, more) => tablePage(summarize(rows), { ...none, ...more }) };
};
test('all cards: only what was measured, a row per resolution, model and system', () => {
  const { row, show } = pages(), windows = { os: 'windows', driver: 'AMD 32.0.32031.1' }, rdna4 = { gpu: '7550:c0', ...windows };
  const rows = [row('a', 1.4), row('a', 5, { preset: 'M' }), row('b', 1.6, { render: [1705, 960], ...windows }), row('a', 1.2, { render: [1280, 720] }), row('a', 1.7, { render: [2560, 1440] }),
    row('c', 0.9, rdna4), row('d', 0.7, { ...rdna4, speed: 'fast' }), row('d', 3, { ...rdna4, preset: 'RR_F' }), row('e', 8, { gpu: '150e:c1', render: [1920, 1080] })];
  assert.deepEqual(table(show(rows)), ['RX 9070 XT | 2560×1440 | K DLSS 4 | Windows | 0.90 Quality', 'RX 9070 XT | 2560×1440 | K DLSS 4, fast | Windows | 0.70 Quality', 'RX 9070 XT | 2560×1440 | RR F Ray Reconstruction | Windows | 3.00 Quality',
    '890M | 2560×1440 | K DLSS 4 | Linux | 8.00 75% scale',
    'RX 7700 XT | 2560×1440 | K DLSS 4 | Linux | 1.20 Performance 1.40 Quality 1.70 DLAA', 'RX 7700 XT | 2560×1440 | K DLSS 4 | Windows | 1.60 Quality', 'RX 7700 XT | 2560×1440 | M DLSS 4.5 | Linux | 5.00 Quality']);
  assert.ok(!show(rows).includes('–')); assert.match(show(rows), /Slowest mode/); assert.ok(!show(rows, { mode: 'Quality' }).includes('Slowest mode'), 'one mode has no range');
  assert.deepEqual(table(show(rows, { gpu: 'AMD Radeon RX 7700 XT' })).map((line) => line.split(' | ').slice(2).join(' ')),
    ['K DLSS 4 Performance from 1280×720 Linux 1.20', 'K DLSS 4 Quality from 1706×960 Linux 1.40', 'K DLSS 4 Quality from 1705×960 Windows 1.60', 'K DLSS 4 DLAA from 2560×1440 Linux 1.70', 'M DLSS 4.5 Quality from 1706×960 Linux 5.00']);
});
test('the bars share one scale, and a very slow card does not shrink them', () => {
  const { row, show } = pages(), perf = { render: [1280, 720] }, bars = (text) => [...text.matchAll(/<svg class="([^"]+)" width="([\d.]+)%"/g)].map((m) => `${m[1]} ${m[2]}`);
  const rows = [row('a', 1, perf), row('a', 2), row('b', 4, { gpu: '744c:c8' })];
  assert.deepEqual(bars(show(rows)), ['low 25.00', 'high 25.00', 'low 100.00']);
  assert.deepEqual(bars(show([...rows, row('c', 3, { gpu: '73df:c1' }), row('d', 80, { gpu: '150e:c1' })])), ['low cut 100.00', 'low 7.14', 'high 7.14', 'low 28.57', 'low 21.43'], 'cut at 4 times the median');
});
test('however much is shared, the pages stay short', () => {
  const { row, show } = pages(), usual = [[1920, 1080], [2560, 1440], [3440, 1440], [3840, 2160]], odd = Array.from({ length: 60 }, (_, i) => [1300 + 7 * i, 800 + 4 * i]), rows = [];
  for (const gpu of ['747e:ff', '744c:c8', '7550:c0', '73df:c1']) {
    for (const output of usual) for (const by of [1, 1.5, 2, 3]) for (const who of ['a', 'b']) rows.push(row(who + gpu, 2, { gpu, output, render: output.map((v) => Math.round(v / by)) }));
    odd.forEach((output, i) => rows.push(row('odd' + i, 2, { gpu, output, render: output.map((v) => Math.round(v / 1.5)) })));
    rows.push(row('scale', 2, { gpu, render: [1939, 1091] })); // 1.32x
  }
  const all = show(rows), card = show(rows, { gpu: 'AMD Radeon RX 7700 XT' }), [open, folded] = card.split('<details class="rest">');
  assert.equal(table(all).length, 32, 'at most 8 rows per card'); assert.match(all, /All 77 times for RX 7700 XT</); assert.equal(table(open).length, 16); assert.match(folded, /^<summary>61 less common settings</);
  assert.equal(table(card).length, 77, 'nothing is lost'); assert.ok(!table(open).some((line) => line.includes('1.32x')));
  assert.ok((all.match(/res=\d+x\d+/g)).length < 15, 'the menu has the sizes people use'); assert.ok(!all.includes('mode=1.32x'));
  assert.match(show(rows, { res: '1307x804' }), /res=1307x804" aria-current="true">1307×804</, 'and the one that is picked');
});
test('the chart has K, M and L side by side on one scale', () => {
  const { row } = pages(), perf = { render: [1280, 720] }, none = { os: '', rdna: '', gpu: '', model: '', res: '', mode: '', d4r: '', all: '' }, rdna4 = { ...perf, gpu: '7550:c0' };
  const text = chartsPage(summarize([row('a', 1.306, perf), row('a', 3.265, { ...perf, preset: 'M' }), row('b', 1.5, { ...perf, os: 'windows', driver: 'AMD 32.0.32031.1' }),
    row('c', 1.2, { ...rdna4, preset: 'L' }), row('d', 1, { ...rdna4, preset: 'L', speed: 'fast' }), row('e', 1.1, { ...rdna4, preset: 'L', speed: 'fast' })]), none);
  const wide = (title) => text.match(new RegExp(`title="${title}[^"]*"><svg width="([\\d.]+)%"`))[1]; // the slowest of all is the RTX 3060 with L, 6.53 ms
  assert.deepEqual([wide('RTX 3060, L'), wide('RX 7700 XT, K: 1.31'), wide('RX 7700 XT, M')], ['100.00', '20.00', '50.00']);
  const card = (name) => text.match(new RegExp(`<tbody class="amd"><tr><th[^>]*>${name}<.*?</tbody>`, 's'))[0];
  assert.equal(card('RX 7700 XT').match(/<tr>/g).length, 2, 'a row per system'); assert.equal(card('RX 7700 XT').match(/<i>–</g).length, 3);
  assert.match(card('RX 9070 XT'), /<b>1\.05<\/b> <small>fast</, 'exact or fast, what more people shared'); assert.ok(!card('RX 9070 XT').includes('1.20'));
});
test('a chart has the most shared cards until someone asks for all', () => {
  const cards = Object.keys(JSON.parse(readFileSync(new URL('../gpus.json', import.meta.url)))).filter((pci) => generation(pci) === 2).slice(0, 60), windows = { os: 'windows', driver: 'AMD 32.0.32031.1' };
  const rows = cards.flatMap((gpu) => [{}, windows].map((more) => ({ ...readResult(result({ gpu, render: [1280, 720], ...more })), code: 'a', day: '2026-12-28' }))), groups = summarize(rows);
  const none = { os: '', rdna: '', gpu: '', model: '', res: '', mode: '', d4r: '', all: '' }, bars = (text) => text.match(/<tbody class="amd"/g).length, some = chartsPage(groups, none), radeon = groups.size / 2;
  assert.ok(radeon > 20); assert.equal(bars(some), 20); assert.ok(some.includes(`<a href="/charts?all=1">Show all ${radeon} Radeon cards</a>`));
  assert.equal(some.match(/, 1 person\)"/g).length, 40, 'both systems in one place');
  assert.equal(bars(chartsPage(groups, { ...none, all: '1' })), radeon); assert.equal(some.match(/<tbody class="nvidia"/g).length, 10);
});
test('K in the nearest mode, if a card has no other', () => {
  const { row } = pages(), none = { os: '', rdna: '', gpu: '', model: '', res: '', mode: '', d4r: '', all: '' };
  const text = chartsPage(summarize([row('a', 1.5, { render: [1920, 1080] }), row('a', 1.6, { render: [2560, 1440] }), row('a', 5, { preset: 'M' })]), none);
  assert.match(text, /RX 7700 XT, K: 1\.50 ms \(Linux, 75% scale, 1 person\)/); assert.match(text, /<b>1\.50<\/b> <small>75% scale</); assert.match(text, /K takes about as long in every mode/);
  assert.ok(!text.includes('RX 7700 XT, M')); assert.ok(!text.includes('1.60'));
});
test('how many people shared', () => {
  const { row, show } = pages(), rows = [row('a', 1.4), row('a', 5, { preset: 'M' }), row('b', 1.6), row('c', 1, { gpu: '7550:c0' })], text = show(rows), part = (name) => text.split('<section').slice(1).find((s) => s.includes(`>${name}</a>`));
  assert.match(part('RX 7700 XT'), /RDNA 3, 2 people</); assert.match(part('RX 9070 XT'), /RDNA 4, 1 person</);
  assert.match(part('RX 7700 XT'), /class="one"><b>5\.00</); assert.ok(!part('RX 7700 XT').includes('class="one"><b>1.50')); assert.ok(!part('RX 9070 XT').includes('class="one"'), 'nothing to tell apart');
  assert.match(show(rows, { gpu: 'AMD Radeon RX 7700 XT' }), /Shared by 2 people\./); assert.ok(!show(rows.slice(3)).includes('From one person'));
  assert.ok(!/>[abc]</.test(text), 'never the codes');
});
test('two cards compared', async () => {
  const { row } = pages(), perf = { render: [1280, 720] }, windows = { os: 'windows', driver: 'AMD 32.0.32031.1' }, xt = { gpu: '7550:c0' };
  const groups = [...summarize([row('a', 2, perf), row('a', 3, { ...perf, ...windows }), row('a', 4, { ...perf, preset: 'M' }), row('a', 7, { preset: 'L' }),
    row('b', 1, { ...xt, ...windows }), row('b', 2, { ...xt, ...perf, preset: 'M' }), row('b', 3, { ...xt, ...perf, preset: 'L' })]).values()], of = (name) => groups.filter((g) => g.name.endsWith(name));
  assert.deepEqual(pairs(of('7700 XT'), of('9070 XT')).map((p) => [p.a.preset, p.a.typical, p.b.typical, p.sameMode]), [['K', 3, 1, false], ['M', 4, 2, true]], 'L has no mode in common, K needs none, and the same system goes first');
  db.exec('DELETE FROM results'); clock += 86_400_000;
  await share(result({ ...perf, median: 2.04, worst: 9 }), '10.6.0.1'); await share(result({ gpu: '7550:c0', output: [3840, 2160], render: [1920, 1080], median: 2, worst: 9 }), '10.6.0.2'); clock += 61_000;
  const page = async (query) => (await fetch(`${base}/compare${query}`)).text(), a = '?a=AMD+Radeon+RX+7700+XT';
  assert.match(await page(''), /Pick two cards\./); assert.match(await page(a), /Pick another card\.</); assert.match(await page(`${a}&b=AMD+Radeon+RX+7700+XT`), /Pick another card\.</);
  assert.match(await page(`${a}&b=%3Cb%3E`), /Pick another card\.</); assert.match(await page(''), /href="\/compare\?b=RTX\+5070">RTX 5070</);
  const text = await page(`${a}&b=RTX+5070`);
  assert.match(text, /<strong>RTX 5070<\/strong> takes <strong>50% less time<\/strong> than RX 7700 XT, at one setting\./); assert.match(text, /<b>1\.02<\/b>/); assert.match(text, /DLSS guide/); assert.ok(!text.includes('style="'));
  assert.match(await page(`${a}&b=AMD+Radeon+RX+9070+XT`), /Nobody has shared the same setting on both cards yet/);
  assert.match(await page('?a=RTX+5090&b=RTX+4090'), /over 9 settings/);
  assert.match(await (await fetch(`${base}/?gpu=AMD+Radeon+RX+7700+XT`)).text(), /href="\/compare\?a=AMD\+Radeon\+RX\+7700\+XT">Compare/);
});
test('one d4r version by itself', async () => {
  db.exec('DELETE FROM results'); clock += 86_400_000;
  const perf = { render: [1280, 720], worst: 3 }, mine = result({ ...perf, median: 1.8, build: '0.2.9' });
  await share(mine, '10.5.0.1'); clock += 86_400_000; await share({ ...mine, median: 1.4, build: '0.2.10' }, '10.5.0.1'); await share(result({ ...perf, median: 1.6, build: '0.2.10' }), '10.5.0.2');
  clock += 61_000; const page = async (query) => (await fetch(`${base}/${query}`)).text(), cell = (time, people) => new RegExp(`<b>${time}</b>${people > 1 ? ` <small>[^<]*${people}\u00a0people<` : '</span>'}`), own = '?gpu=AMD+Radeon+RX+7700+XT';
  assert.match(await page(own), cell('1\\.50', 2)); assert.match(await page(own + '&d4r=0.2.9'), cell('1\\.80', 1)); assert.match(await page(own + '&d4r=0.2.10'), cell('1\\.50', 2));
  assert.match(await page(own + '&d4r=9.9'), cell('1\\.50', 2)); assert.match(await page('charts?d4r=0.2.9'), /RX 7700 XT, K: 1\.80 ms \(Linux, 1 person\)/);
  assert.match(await page(own), /d4r=0\.2\.10">0\.2\.10<.*d4r=0\.2\.9">0\.2\.9</, 'the newest version first');
});
test('sharing the same thing twice', async () => {
  db.exec('DELETE FROM results'); clock += 86_400_000;
  const mine = result({ median: 1.5 }), at = '10.3.0.1', rows = () => db.prepare('SELECT median FROM results').all().map((r) => r.median);
  await share(mine, at); await share({ ...mine, median: 1.4 }, at);
  assert.deepEqual(rows(), [1.4], 'the newer one replaces the older one');
  clock += 61_000; assert.match(await (await fetch(base)).text(), /<span><b>1\.40<\/b>/, 'still one person');
});
