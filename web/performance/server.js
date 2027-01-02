// d4r.ayois.gay: requests, limits and the database.
import { createServer } from 'node:http';
import { createHash, createHmac, randomBytes, timingSafeEqual } from 'node:crypto';
import { DatabaseSync } from 'node:sqlite';
import { pathToFileURL } from 'node:url';
import { CODE, STYLE_HASH, chartsPage, choicesOf, comparable, comparePage, codeOf, isId, isPossible, missingPage, privacyPage, rdnaName, readReport, readResult, reportPage, summarize, tablePage } from './lib.js';

const BODY = 2048;          // bytes
const ROWS = 300;           // results per report
const POSTS = 40, REPORTS = 5; // per address: requests per 10 min, new reports per day
const TABLE_AGE = 60_000;   // ms
const PAGES = 100;          // built pages kept that long
const FRESH = { 'Cache-Control': 'public, max-age=60' };
const RULES = JSON.stringify({ prerender: [{ where: { href_matches: '/*' }, eagerness: 'moderate' }] }); // load a link on hover
const MEASURING = 10_000, TICKET_AGE = 180_000; // ms: allowed ticket age

export function openDatabase(file) {
  const db = new DatabaseSync(file);
  db.exec(`PRAGMA journal_mode = WAL; PRAGMA busy_timeout = 3000;
    CREATE TABLE IF NOT EXISTS results (
      code TEXT NOT NULL, build TEXT NOT NULL, os TEXT NOT NULL, gpu TEXT NOT NULL, driver TEXT NOT NULL,
      preset TEXT NOT NULL, speed TEXT NOT NULL, rw INTEGER NOT NULL, rh INTEGER NOT NULL, ow INTEGER NOT NULL, oh INTEGER NOT NULL,
      phase TEXT NOT NULL, -- unused, always 'start'
      frames INTEGER NOT NULL, median REAL NOT NULL, worst REAL NOT NULL, day TEXT NOT NULL,
      stages TEXT, -- JSON, name: microseconds
      PRIMARY KEY (code, build, os, gpu, preset, speed, rw, rh, ow, oh, phase)) STRICT, WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS hidden (code TEXT PRIMARY KEY) STRICT, WITHOUT ROWID;`);
  if (!db.prepare('PRAGMA table_info(results)').all().some((column) => column.name === 'stages')) db.exec('ALTER TABLE results ADD COLUMN stages TEXT');
  return db;
}

// Hashed addresses, in memory only, reset daily.
class Limits {
  constructor(now) { this.now = now; this.reset(); }
  reset() { this.salt = randomBytes(32); this.day = Math.floor(this.now() / 86_400_000); this.posts = new Map(); this.reports = new Map(); this.window = 0; }
  key(address) {
    if (Math.floor(this.now() / 86_400_000) !== this.day) this.reset();
    const net = address.includes(':') ? address.split(':').slice(0, 4).join(':') : address; // an IPv6 household is a /64
    return createHash('sha256').update(this.salt).update(net).digest('base64');
  }
  post(key) {
    const window = Math.floor(this.now() / 600_000);
    if (window !== this.window) { this.window = window; this.posts.clear(); }
    const count = (this.posts.get(key) ?? 0) + 1;
    this.posts.set(key, count);
    return count <= POSTS;
  }
  report(key) {
    const count = (this.reports.get(key) ?? 0) + 1;
    if (count > REPORTS) return false;
    this.reports.set(key, count);
    return true;
  }
}

// One ticket: one person, one result per model.
class Tickets {
  constructor(now) { this.now = now; this.key = randomBytes(32); this.used = new Map(); }
  sign(text) { return createHmac('sha256', this.key).update(text).digest('base64url').slice(0, 24); }
  give() {
    const text = `${this.now().toString(36)}.${randomBytes(9).toString('base64url')}`;
    return `${text}.${this.sign(text)}`;
  }
  accepts(ticket, code, preset) {
    const end = ticket.lastIndexOf('.'), text = ticket.slice(0, end), signature = Buffer.from(ticket.slice(end + 1)), own = Buffer.from(this.sign(text));
    if (signature.length !== own.length || !timingSafeEqual(signature, own)) return false;
    const age = this.now() - parseInt(text, 36), used = this.used.get(text);
    return age >= MEASURING && age <= TICKET_AGE && (!used || (used.code === code && !used.presets.has(preset)));
  }
  use(ticket, code, preset) {
    for (const [text, { at }] of this.used) if (this.now() - at > TICKET_AGE) this.used.delete(text); else break;
    const text = ticket.slice(0, ticket.lastIndexOf('.'));
    if (!this.used.has(text)) this.used.set(text, { at: this.now(), code, presets: new Set() });
    this.used.get(text).presets.add(preset);
  }
}

export function createSite(db, { now = Date.now } = {}) {
  const limits = new Limits(now), tickets = new Tickets(now);
  const known = db.prepare('SELECT COUNT(*) AS rows FROM results WHERE code = ?');
  const save = db.prepare(`INSERT OR REPLACE INTO results (code, build, os, gpu, driver, preset, speed, rw, rh, ow, oh, phase, frames, median, worst, day, stages)
    VALUES (:code, :build, :os, :gpu, :driver, :preset, :speed, :rw, :rh, :ow, :oh, 'start', :frames, :median, :worst, :day, :stages)`);
  const own = db.prepare('SELECT * FROM results WHERE code = ?');
  const remove = db.prepare('DELETE FROM results WHERE code = ?');
  const all = db.prepare('SELECT * FROM results WHERE code NOT IN (SELECT code FROM hidden)');
  const isHidden = db.prepare('SELECT 1 FROM hidden WHERE code = ?');
  const unhide = db.prepare('DELETE FROM hidden WHERE code = ?');
  let rows = [], versions = [], tables = new Map(), pages = new Map(), choices, tableAt = -Infinity;
  const groups = (version = '') => {
    if (now() - tableAt > TABLE_AGE) {
      rows = all.all(); tables = new Map(); pages = new Map(); choices = undefined; tableAt = now();
      versions = [...new Set(rows.map((r) => r.build))].sort((a, b) => b.localeCompare(a, 'en', { numeric: true }));
    }
    if (!tables.has(version)) tables.set(version, summarize(version ? rows.filter((r) => r.build === version) : rows));
    return tables.get(version);
  };
  const choicesIn = (found) => { // filter values that exist
    const each = [...found.values()], of = (get) => [...new Set(each.map(get))];
    return { ...choicesOf(each), os: of((g) => g.os), rdna: of((g) => rdnaName(g.gpu)), gpu: of((g) => g.name), d4r: versions };
  };

  function answer(res, status, type, body, extra = {}) {
    res.writeHead(status, {
      'Content-Type': type, 'Content-Length': Buffer.byteLength(body), 'Cache-Control': 'no-store',
      'Content-Security-Policy': `default-src 'none'; style-src 'sha256-${STYLE_HASH}'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'`,
      'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'no-referrer', ...extra,
    });
    res.end(res.req.method === 'HEAD' ? undefined : body);
  }
  const html = (res, status, body, extra) => answer(res, status, 'text/html; charset=utf-8', body, { 'Speculation-Rules': '"/rules.json"', ...extra });
  const kept = (key, make) => {
    const page = pages.get(key) ?? Buffer.from(make());
    if (pages.size < PAGES) pages.set(key, page);
    return page;
  };
  const json = (res, status, value) => answer(res, status, 'application/json', JSON.stringify(value));

  function post(req, res, url) {
    const address = String(req.headers['cf-connecting-ip'] ?? req.socket.remoteAddress ?? '');
    const key = limits.key(address);
    if (!limits.post(key)) { req.resume(); return json(res, 429, { error: 'too many requests' }); }
    if (url.pathname === '/api/start') { req.resume(); return json(res, 200, { ticket: tickets.give() }); }
    if (Number(req.headers['content-length'] ?? 0) > BODY) { req.resume(); return json(res, 413, { error: 'too large' }); }
    const chunks = [];
    let bytes = 0;
    req.on('data', (chunk) => { bytes += chunk.length; if (bytes <= BODY) chunks.push(chunk); });
    req.on('error', () => {});
    req.on('end', () => {
      if (bytes > BODY) return json(res, 413, { error: 'too large' });
      let body;
      try { body = JSON.parse(Buffer.concat(chunks).toString('utf8')); } catch { return json(res, 400, { error: 'not JSON' }); }
      try {
        if (url.pathname === '/api/delete') {
          if (!isId(body?.id) || Object.keys(body).length !== 1) return json(res, 400, { error: 'not an ID' });
          const deleted = Number(remove.run(codeOf(body.id)).changes);
          unhide.run(codeOf(body.id));
          tableAt = -Infinity;
          return json(res, 200, { deleted });
        }
        const result = readResult(body);
        if (!result) return json(res, 400, { error: 'not a result' });
        if (!tickets.accepts(body.ticket, result.code, result.preset)) return json(res, 409, { error: 'no valid ticket' });
        if (!isPossible(result)) return json(res, 422, { error: 'd4r does not run this model like that on this card' });
        const { rows } = known.get(result.code);
        if (rows >= ROWS) return json(res, 429, { error: 'this report is full' });
        if (rows === 0 && !limits.report(key)) return json(res, 429, { error: 'too many new reports' });
        tickets.use(body.ticket, result.code, result.preset);
        save.run({ ...result, day: new Date(now()).toISOString().slice(0, 10) });
        return json(res, 200, { report: result.code });
      } catch (error) {
        console.error('request failed:', error.message);
        return json(res, 500, { error: 'failed' });
      }
    });
  }

  const server = createServer({ requestTimeout: 10_000, headersTimeout: 8_000, maxHeaderSize: 8192 }, (req, res) => {
    let url;
    try { url = new URL(req.url, 'http://site'); } catch { return json(res, 400, { error: 'bad address' }); }
    const path = url.pathname;
    if (path === '/api/start' || path === '/api/results' || path === '/api/delete')
      return req.method === 'POST' ? post(req, res, url) : json(res, 405, { error: 'POST only' });
    if (req.method !== 'GET' && req.method !== 'HEAD') return json(res, 405, { error: 'GET only' });
    try {
      if (path === '/' || path === '/charts') {
        const found = groups(), asked = (name) => url.searchParams.get(name) ?? '';
        choices ??= choicesIn(found);
        const filters = Object.fromEntries(['os', 'rdna', 'gpu', 'model', 'res', 'mode', 'd4r'].map((name) => [name, choices[name].includes(asked(name)) ? asked(name) : '']));
        const key = path + JSON.stringify(filters) + (asked('all') === '1');
        if (path === '/') return html(res, 200, kept(key, () => tablePage(found, filters, versions, groups(filters.d4r))), FRESH);
        return html(res, 200, kept(key, () => chartsPage(found, { ...filters, model: ['K', 'M', 'L'].includes(filters.model) ? filters.model : '', all: asked('all') === '1' ? '1' : '' }, versions, groups(filters.d4r))), FRESH);
      }
      if (path === '/compare') {
        const found = groups(), names = comparable([...found.values()]), asked = (name) => (names.includes(url.searchParams.get(name)) ? url.searchParams.get(name) : '');
        const a = asked('a'), b = asked('b') === a ? '' : asked('b');
        return html(res, 200, kept(path + JSON.stringify([a, b]), () => comparePage(found, { a, b })), FRESH);
      }
      if (path === '/privacy') return html(res, 200, privacyPage(), FRESH);
      if (path === '/rules.json') return answer(res, 200, 'application/speculationrules+json', RULES, { 'Cache-Control': 'public, max-age=3600' });
      if (path === '/healthz') { known.get(''); return answer(res, 200, 'text/plain', 'ok'); }
      const code = path.slice(1);
      if (CODE.test(code)) {
        const rows = own.all(code), robots = { 'X-Robots-Tag': 'noindex' };
        return rows.length ? html(res, 200, reportPage(code, readReport(rows, groups()), isHidden.get(code) !== undefined), robots) : html(res, 404, missingPage(), robots);
      }
      return html(res, 404, missingPage());
    } catch (error) {
      console.error('page failed:', error.message);
      return json(res, 500, { error: 'failed' });
    }
  });
  server.maxConnections = 200;
  return server;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const db = openDatabase(process.env.DATABASE ?? 'results.sqlite');
  const server = createSite(db);
  server.listen(Number(process.env.PORT ?? 8083), process.env.HOST ?? '127.0.0.1', () => console.log('listening'));
  const stop = () => server.close(() => { db.close(); process.exit(0); });
  process.on('SIGTERM', stop);
  process.on('SIGINT', stop);
}
