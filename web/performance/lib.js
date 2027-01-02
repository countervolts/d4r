// Result checks, report codes and pages.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

export const PRESETS = {
  K: 'K (DLSS 4)', M: 'M (DLSS 4.5)', L: 'L (DLSS 4.5)', E: 'E (DLSS 3)', F: 'F (DLSS 3)',
  RR_D: 'Ray Reconstruction D', RR_E: 'Ray Reconstruction E', RR_F: 'Ray Reconstruction F',
};
export const SLOWER_THAN_CARD = 1.25; // times the typical time
export const ENOUGH_PEOPLE = 5;
const GPUS = JSON.parse(readFileSync(new URL('./gpus.json', import.meta.url), 'utf8'));
const NVIDIA = JSON.parse(readFileSync(new URL('./nvidia.json', import.meta.url), 'utf8'));
const STYLE = readFileSync(new URL('./style.css', import.meta.url), 'utf8');
export const STYLE_HASH = createHash('sha256').update(STYLE).digest('base64'); // for the CSP
const ALPHABET = '23456789abcdefghjkmnpqrstuvwxyz'; // no 0/o, 1/l/i
const ID = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
export const CODE = /^[2-9a-hjkmnp-z]{5}-[2-9a-hjkmnp-z]{4}-[2-9a-hjkmnp-z]{4}-[2-9a-hjkmnp-z]{5}$/;

const inOrder = new Intl.Collator('en', { numeric: true }).compare; // shared: slow to create

export const isId = (id) => typeof id === 'string' && ID.test(id);
// Only the code is stored, never the ID.
export function codeOf(id) {
  const hash = createHash('sha256').update('d4r-report:' + id).digest();
  const text = Array.from(hash.subarray(0, 18), (byte) => ALPHABET[byte % 31]).join('');
  return [text.slice(0, 5), text.slice(5, 9), text.slice(9, 13), text.slice(13)].join('-');
}

const whole = (v, low, high) => Number.isInteger(v) && v >= low && v <= high;
const time = (v) => typeof v === 'number' && Number.isFinite(v) && v >= 0.02 && v <= 1000;
const size = (v) => Array.isArray(v) && v.length === 2 && whole(v[0], 64, 16384) && whole(v[1], 64, 16384);
const FIELDS = ['v', 'ticket', 'id', 'build', 'os', 'gpu', 'driver', 'preset', 'speed', 'render', 'output', 'frames', 'median', 'worst'];
// The engine's stages, in no order: a result has them in the order they ran. Keep in step with the labels in engine/game*.cpp.
const layer = (name, n) => Array.from({ length: n }, (_, i) => [name.slice(0, 3).toLowerCase() + i, `${name} ${i}`]);
const STAGES = {
  prepare: 'Prepare', setup: 'Setup', exposure: 'Exposure', input: 'Input', input_exposure: 'Input and exposure', ...Object.fromEntries([...layer('Encoder', 6), ...layer('Decoder', 6)]),
  network: 'Network', external_network_wait: 'Network', expansion: 'Expansion', reconstruction: 'Reconstruction', downsample: 'Downsample', sync: 'Sync', output: 'Output',
};
const STAGES_OFF = 0.15; // how far their sum may be from the time
function areStages(v, median) {
  if (typeof v !== 'object' || v === null || Array.isArray(v)) return false;
  const each = Object.entries(v), sum = each.reduce((all, [, time]) => all + time, 0) / 1000;
  return each.length > 1 && each.every(([name, time]) => Object.hasOwn(STAGES, name) && whole(time, 0, 1_000_000)) && Math.abs(sum - median) <= STAGES_OFF * median;
}
// The checked result, or null. Version 3 is version 2 with the stages in microseconds.
export function readResult(body) {
  if (body === null || typeof body !== 'object' || Array.isArray(body)) return null;
  const fields = body.v === 3 ? [...FIELDS, 'stages'] : FIELDS;
  if (Object.keys(body).length !== fields.length || !fields.every((name) => Object.hasOwn(body, name))) return null;
  const { id, build, os, gpu, driver, preset, speed, render, output, frames, median, worst } = body;
  const text = (v, pattern) => typeof v === 'string' && pattern.test(v);
  if (![2, 3].includes(body.v) || !text(body.ticket, /^[0-9A-Za-z._-]{20,80}$/) || !isId(id) || !text(build, /^[0-9A-Za-z][0-9A-Za-z.+_-]{0,39}$/) || !['linux', 'windows'].includes(os) ||
      !text(gpu, /^[0-9a-f]{4}:[0-9a-f]{2}$/) || !text(driver, /^(Mesa|AMD) [0-9][0-9A-Za-z.+~_-]{0,31}$/) ||
      typeof preset !== 'string' || !Object.hasOwn(PRESETS, preset) || !['exact', 'fast'].includes(speed) ||
      !size(render) || !size(output) || render[0] > output[0] || render[1] > output[1] ||
      !whole(frames, 100, 1000000) || !time(median) || !time(worst) || worst < median || (body.v === 3 && !areStages(body.stages, median))) return null;
  const round = (v) => Math.round(v * 1000) / 1000;
  return { code: codeOf(id), build, os, gpu, driver, preset, speed, rw: render[0], rh: render[1], ow: output[0], oh: output[1],
           frames, median: round(median), worst: round(worst), stages: body.v === 3 ? JSON.stringify(body.stages) : null };
}

// Chips missing from amdgpu.ids.
const CHIPS = {
  '1114': 'AMD Radeon 840M / 860M', '13c0': 'AMD Radeon 610M', '1435': 'Steam Deck OLED', '1506': 'AMD Radeon 610M', '150e': 'AMD Radeon 880M / 890M',
  '1586': 'AMD Radeon 8050S / 8060S', '15bf': 'AMD Radeon 740M / 760M / 780M', '15c8': 'AMD Radeon 740M', '163f': 'Steam Deck LCD', '164d': 'AMD Radeon 660M / 680M',
  '164e': 'AMD Radeon 610M', '1681': 'AMD Radeon 660M / 680M', '1900': 'AMD Radeon 760M / 780M', '1901': 'AMD Radeon 740M', '1902': 'AMD Radeon 820M / 840M',
};
function knownName(pci) {
  const chip = pci.slice(0, 4);
  if (GPUS[pci] && !GPUS[pci].startsWith('AMD Custom GPU')) return GPUS[pci];
  if (Object.hasOwn(CHIPS, chip)) return CHIPS[chip];
  const same = new Set(Object.keys(GPUS).filter((key) => key.startsWith(chip)).map((key) => GPUS[key]));
  return same.size === 1 ? [...same][0] : null;
}
export const gpuName = (pci) => knownName(pci) ?? `AMD GPU ${pci}`;
// RDNA generation, 0 if unsupported.
export function generation(pci) {
  const chip = parseInt(pci.slice(0, 4), 16), within = (low, high) => chip >= low && chip <= high;
  if (within(0x73a0, 0x73ff) || within(0x7420, 0x743f) || [0x13c0, 0x1435, 0x1506, 0x163f, 0x164d, 0x164e, 0x1681].includes(chip)) return 2;
  if (within(0x7440, 0x749f) || [0x1114, 0x150e, 0x1586, 0x15bf, 0x15c8, 0x1900, 0x1901, 0x1902].includes(chip)) return 3;
  return within(0x7550, 0x759f) ? 4 : 0;
}
export const rdnaName = (pci) => `RDNA ${['1114', '150e', '1586', '1902'].includes(pci.slice(0, 4)) ? '3.5' : generation(pci)}`;
// Keep in step with the engine: Model::isFast(), MModel::isFast(), rr-f-fast.
export function isPossible({ gpu, os, driver, preset, speed }) {
  const rdna = generation(gpu);
  if (!rdna || !knownName(gpu) || (os === 'windows' && !driver.startsWith('AMD '))) return false;
  if (speed === 'exact' || preset === 'RR_F') return true;
  if (preset === 'K') return os === 'windows' && rdna === 4;
  if (preset === 'M' || preset === 'L') return rdna === 4 || (os === 'windows' && rdna === 3);
  return false;
}
const MODES = { DLAA: 1, Quality: 1.5, Balanced: 1.724, Performance: 2, 'Ultra Performance': 3 };
const scaleOf = (mode) => MODES[mode] ?? parseFloat(mode); // for sorting
export function quality(r) {
  const ratio = r.ow / r.rw;
  for (const [name, want] of Object.entries(MODES))
    if (Math.abs(ratio - want) < 0.02 * want) return name;
  return `${ratio.toFixed(2)}x`;
}

// By mode: games round render sizes differently.
const groupKey = (r) => [gpuName(r.gpu), r.os, r.preset, r.speed, r.ow, r.oh, quality(r)].join('|');
const at = (sorted, share) => {
  const place = (sorted.length - 1) * share, low = Math.floor(place);
  return sorted[low] + (sorted[Math.min(low + 1, sorted.length - 1)] - sorted[low]) * (place - low);
};
const newer = (a, b) =>
  (a.day ?? '').localeCompare(b.day ?? '') || inOrder(a.build, b.build) || b.median - a.median;
// One row per card, system, model and resolution, with each person's newest result.
export function summarize(rows) {
  const groups = new Map();
  for (const row of rows) {
    const key = groupKey(row);
    if (!groups.has(key)) groups.set(key, { ...row, name: gpuName(row.gpu), newest: new Map() });
    const { newest } = groups.get(key), other = newest.get(row.code);
    if (!other || newer(row, other) > 0) newest.set(row.code, row);
  }
  for (const [key, { newest, ...group }] of groups) {
    const sorted = [...newest.values()].map((row) => row.median).sort((a, b) => a - b);
    const typical = at(sorted, 0.5), away = (row) => Math.abs(row.median - typical);
    const { stages = null } = [...newest.values()].filter((row) => row.stages).sort((a, b) => away(a) - away(b))[0] ?? {}; // one real result's, so they add up
    groups.set(key, { ...group, stages, codes: [...newest.keys()], people: sorted.length, typical, low: at(sorted, 0.25), high: at(sorted, 0.75) });
  }
  return groups;
}

export function readReport(rows, groups) {
  return rows.map((row) => {
    const { people = 0, typical: usual } = groups.get(groupKey(row)) ?? {}, typical = people > 1 ? usual : null;
    const notes = typical && people >= ENOUGH_PEOPLE && row.median > typical * SLOWER_THAN_CARD ? ['slower-than-card'] : [];
    return { ...row, name: gpuName(row.gpu), people, typical, notes };
  });
}

// --------------------------------------------------------------------------------------------------------------- pages
const escape = (v) => String(v).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const ms = (v) => (v == null ? '–' : `${v.toFixed(2)} ms`);
const osName = { linux: 'Linux', windows: 'Windows' };
const short = (name) => name.replace('AMD Radeon ', '').replace(/ Graphics$/, '');
const resolution = (r) => `${r.ow}×${r.oh} <small>${escape(quality(r))}, from ${r.rw}×${r.rh}</small>`;
const model = (preset, speed) => {
  const [, name, more] = PRESETS[preset].match(/^(\w) \((.+)\)$/) ?? [, preset.replace('_', ' '), 'Ray Reconstruction'];
  return `${name} <small>${more}${speed === 'fast' ? ', fast' : ''}</small>`;
};

function page(title, main, { hidden = false } = {}) {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
${hidden ? '<meta name="robots" content="noindex">\n' : ''}<title>${escape(title)}</title>
<style>${STYLE}</style>
</head>
<body>
<header><a href="/">d4r performance</a><nav><a href="/charts">Charts</a><a href="/compare">Compare</a><a href="https://github.com/countervolts/d4r">d4r on GitHub</a><a href="/privacy">What is stored</a></nav></header>
<main>
${main}
</main>
<footer>Shared by d4r users, not verified.</footer>
</body>
</html>
`;
}
// The page with some filters changed.
const address = (path, filters, change) => {
  const query = new URLSearchParams(Object.entries({ ...filters, ...change }).filter(([, v]) => v)).toString();
  return escape(query ? `${path}?${query}` : path);
};
// A menu of links, no script.
function menu(path, label, name, values, filters, all = [['', 'All']]) {
  const chosen = filters[name], shown = values.find(([value]) => value === chosen)?.[1];
  const items = [...all, ...values].map(([value, text]) => `<li><a href="${address(path, filters, { [name]: value })}"${value === chosen ? ' aria-current="true"' : ''}>${escape(text)}</a></li>`);
  return `<div class="menu"><details name="filter"><summary><b><span>${label}</span>${shown ? ` ${escape(shown)}` : ''}</b></summary><ul>${items.join('')}</ul></details></div>`;
}
const newestCardsFirst = (a, b) => rdnaName(b.gpu).localeCompare(rdnaName(a.gpu)) || inOrder(a.name, b.name);
const generationPicker = (all, filters) => `<p class="cards">${['', ...[...new Set(all.map((g) => rdnaName(g.gpu)))].sort().reverse()].map((rdna) =>
  `<a href="${address('/', filters, { rdna })}"${filters.rdna === rdna ? ' aria-current="true"' : ''}>${rdna || 'All cards'}</a>`).join('')}</p>`;

// K runs at the output resolution, so its time hardly changes with the mode (docs/performance.md).
const ANY_MODE = 'K';
const countOf = (n) => `${n} ${n === 1 ? 'person' : 'people'}`;
// Of some times, those in the wanted mode, or for K the ones in the nearest mode.
function nearestMode(times, preset, wanted) {
  const exact = times.filter((g) => quality(g) === wanted);
  if (exact.length || preset !== ANY_MODE) return exact;
  const away = (g) => Math.abs(g.ow / g.rw - scaleOf(wanted)), least = Math.min(...times.map(away));
  return times.filter((g) => away(g) === least).slice(0, 1);
}

// NVIDIA's times are for Performance mode only.
const sizeOf = (g) => `${g.ow}x${g.oh}`;
const area = (size) => size.split('x').reduce((a, b) => a * b, 1);
const isCommon = (size) => NVIDIA.outputs.includes(size);
function mostSharedSizes(groups) {
  const people = new Map();
  for (const g of groups) people.set(sizeOf(g), (people.get(sizeOf(g)) ?? 0) + g.people);
  return [...people.keys()].sort((a, b) => people.get(b) - people.get(a) || isCommon(b) - isCommon(a) || area(a) - area(b));
}
export function choicesOf(all) {
  const found = (get, more) => [...new Set([...all.map(get), ...more])];
  return {
    model: Object.keys(PRESETS).filter((p) => ['K', 'M', 'L'].includes(p) || all.some((g) => g.preset === p)),
    res: found(sizeOf, NVIDIA.outputs).sort((a, b) => area(a) - area(b)),
    mode: found(quality, ['Performance']).sort((a, b) => scaleOf(a) - scaleOf(b)),
  };
}
export function chartBars(all, { os, rdna, gpu, model, res, mode }) {
  const preset = model || 'K', wanted = mode || 'Performance';
  const some = all.filter((g) => g.preset === preset && (!os || g.os === os) && (!rdna || rdnaName(g.gpu) === rdna) && (!gpu || g.name === gpu));
  const cards = [...Map.groupBy(some, (g) => [g.name, g.os, g.speed, sizeOf(g)].join('|')).values()].flatMap((times) => nearestMode(times, preset, wanted));
  const people = (size) => cards.filter((g) => sizeOf(g) === size).reduce((sum, g) => sum + g.people, 0);
  const size = res || NVIDIA.outputs.reduce((best, next) => (people(next) > people(best) ? next : best), '2560x1440'), at = NVIDIA.outputs.indexOf(size);
  const radeon = cards.filter((g) => sizeOf(g) === size).map((g) => ({ name: short(g.name), more: osName[g.os] + (g.speed === 'fast' ? ', fast' : ''), os: osName[g.os], speed: g.speed, time: g.typical, people: g.people, mode: quality(g) === wanted ? '' : modeName(g) }));
  const nvidia = wanted === 'Performance' && at >= 0 ? Object.entries(NVIDIA.cards).map(([name, times]) => ({ name, time: times[preset][at], nvidia: true })) : [];
  return { preset, size, mode: wanted, radeon: radeon.length, nvidia: nvidia.length, bars: [...radeon, ...nvidia].sort((a, b) => a.time - b.time) };
}
const CARDS = 20; // Radeon cards before "Show all"
const COMPARED = ['K', 'M', 'L'];
// One row per card and system, a column per model, one scale.
function chart(found, everything, link) {
  const cards = new Map(), middle = {}, { size, mode } = found.K;
  for (const p of COMPARED) {
    middle[p] = found[p].bars[found[p].bars.length >> 1]?.time;
    for (const b of found[p].bars) {
      if (!cards.has(b.name)) cards.set(b.name, { name: b.name, nvidia: b.nvidia, people: 0, best: {}, systems: new Map() });
      const card = cards.get(b.name), system = b.os ?? '';
      card.people += b.people ?? 0; card.best[p] ??= b.time;
      if (!card.systems.has(system)) card.systems.set(system, {});
      const times = card.systems.get(system), other = times[p]; // exact or fast, the most shared
      if (!other || b.people > other.people || (b.people === other.people && b.speed === 'exact')) times[p] = b;
    }
  }
  // Cards can lack a model, so sort by the average time relative to each model's median.
  const speed = (card) => { const own = Object.entries(card.best).map(([p, time]) => time / middle[p]); return own.reduce((x, y) => x + y, 0) / own.length; };
  const radeon = [...cards.values()].filter((c) => !c.nvidia), shared = new Set(radeon.toSorted((x, y) => y.people - x.people).slice(0, everything ? undefined : CARDS));
  const shown = [...cards.values()].filter((c) => c.nvidia || shared.has(c)).sort((x, y) => speed(x) - speed(y));
  const bars = shown.flatMap((c) => [...c.systems.values()].flatMap((times) => Object.values(times)));
  const most = Math.max(...bars.map((b) => b.time * (b.mode ? 1.4 : 1))); // room for the mode
  const cell = (p, b) => { // SVG widths: the CSP blocks inline styles
    if (!b) return `<td class="${p}"><i>–</i></td>`;
    const who = b.nvidia ? 'NVIDIA' : `${b.more}, ${b.mode ? `${b.mode}, ` : ''}${countOf(b.people)}`, notes = [b.speed === 'fast' ? 'fast' : '', b.mode].filter(Boolean).join(', ');
    return `<td class="${p}"><span title="${escape(`${b.name}, ${p}: ${ms(b.time)} (${who})`)}"><svg width="${(100 * b.time / most).toFixed(2)}%" aria-hidden="true"></svg><b>${b.time.toFixed(2)}</b>${notes ? ` <small>${notes}</small>` : ''}</span></td>`;
  };
  const rows = (c) => [...c.systems].sort(([x], [y]) => x.localeCompare(y)).map(([system, times], i) =>
    `<tr>${i ? '' : `<th scope="rowgroup" rowspan="${c.systems.size}">${escape(c.name)}</th>`}<th scope="row">${system}</th>${COMPARED.map((p) => cell(p, times[p])).join('')}</tr>`).join('\n');
  const notes = [radeon.length ? '' : 'No Radeon times for this yet.', bars.some((b) => b.mode) ? `K takes about as long in every mode, so cards without a ${escape(mode)} time show another one.` : '',
    found.K.nvidia ? `NVIDIA: from its <a href="${NVIDIA.source}">DLSS guide</a>, not in game.` : mode === 'Performance' ? 'NVIDIA has no times for this resolution.' : 'NVIDIA only publishes Performance mode.'].filter(Boolean);
  return `<section class="chart pick-${found.picked}"><h2>${escape(size.replace('x', '×'))}, ${escape(mode)}</h2>
<p class="small">GPU time per frame in ms. Lower is better.</p>
${shown.length ? `${radeon.length && found.K.nvidia ? '<p class="legend"><i class="amd"></i>AMD with d4r <i class="nvidia"></i>NVIDIA</p>\n' : ''}<table class="compare">
<thead><tr><th><span class="unseen">Card</span></th><th><span class="unseen">System</span></th>${COMPARED.map((p) => `<th scope="col" class="${p}">${model(p)}</th>`).join('')}</tr></thead>
${shown.map((c) => `<tbody class="${c.nvidia ? 'nvidia' : 'amd'}">${rows(c)}</tbody>`).join('\n')}
</table>` : ''}
${radeon.length > shared.size ? `<p><a href="${link}">Show all ${radeon.length} Radeon cards</a></p>\n` : ''}<p class="small">${notes.join(' ')}</p></section>`;
}

const systemMenu = (path, all, filters) => menu(path, 'System', 'os', Object.keys(osName).filter((name) => all.some((g) => g.os === name)).map((name) => [name, osName[name]]), filters);
const versionMenu = (path, versions, filters) => menu(path, 'd4r version', 'd4r', versions.map((v) => [v, v]), filters);
const generationMenu = (path, all, filters) => menu(path, 'Generation', 'rdna', [...new Set(all.map((g) => rdnaName(g.gpu)))].sort().map((g) => [g, g]), filters);
const cardMenu = (path, all, filters) => menu(path, 'Card', 'gpu', [...new Set(all.map((g) => g.name))].sort((a, b) => inOrder(a, b)).map((c) => [c, short(c)]), filters);
// Menus list the most shared sizes and the named modes.
const SIZES_IN_MENU = 10;
function usual(all, choices, filters) {
  const sizes = new Set([...NVIDIA.outputs, ...mostSharedSizes(all).slice(0, SIZES_IN_MENU), filters.res]);
  return { ...choices, res: choices.res.filter((size) => sizes.has(size)), mode: choices.mode.filter((mode) => Object.hasOwn(MODES, mode) || mode === filters.mode) };
}
const modelMenu = (path, choices, filters) => menu(path, 'Model', 'model', choices.model.map((p) => [p, PRESETS[p]]), filters);
const settingMenus = (path, choices, filters, any) => menu(path, 'Resolution', 'res', choices.res.map((r) => [r, r.replace('x', '×')]), filters, any) + menu(path, 'Mode', 'mode', choices.mode.map((m) => [m, m]), filters, any);

// groups: all, for the menus; shown: the chosen d4r version
export function chartsPage(groups, filters, versions = [], shown = groups) {
  const all = [...groups.values()], some = [...shown.values()], each = (res) => Object.fromEntries(COMPARED.map((p) => [p, chartBars(some, { ...filters, model: p, res })]));
  const people = (res) => Object.values(each(res)).flatMap((f) => f.bars).reduce((sum, b) => sum + (b.people ?? 0), 0);
  const size = filters.res || NVIDIA.outputs.map((res) => [res, people(res)]).reduce((best, next) => (next[1] > best[1] ? next : best), ['2560x1440', 0])[0];
  const found = { ...each(size), picked: filters.model || 'K' }, picked = { ...filters, model: found.picked, res: size, mode: found.K.mode };
  return page('d4r charts', `<h1>DLSS times by card</h1>
<div class="menus">${settingMenus('/charts', usual(all, choicesOf(all), picked), picked, [])}${systemMenu('/charts', all, filters)}${generationMenu('/charts', all, filters)}${cardMenu('/charts', all, filters)}${versionMenu('/charts', versions, filters)}</div>
<p class="cards models">${COMPARED.map((p) => `<a href="${address('/charts', picked, { model: p })}"${p === found.picked ? ' aria-current="true"' : ''}>${escape(PRESETS[p])}</a>`).join('')}</p>
${chart(found, filters.all, address('/charts', filters, { all: '1' }))}`);
}
// Every time says what it is, so nothing is empty: cards rarely share the same settings.
const isNamed = (g) => Object.hasOwn(MODES, quality(g));
const modeName = (g) => (isNamed(g) ? quality(g) : `${Math.round(100 * g.rw / g.ow)}% scale`);
const models = Object.keys(PRESETS);
const inListOrder = (a, b) => newestCardsFirst(a, b) || a.ow * a.oh - b.ow * b.oh || a.ow - b.ow || models.indexOf(a.preset) - models.indexOf(b.preset) ||
  a.speed.localeCompare(b.speed) || scaleOf(quality(b)) - scaleOf(quality(a)) || a.os.localeCompare(b.os);
// The longest bar. A few very slow times do not shrink the rest, their bars are cut.
const CUT_FROM = 4; // times the median
function longest(times) {
  const sorted = times.toSorted((a, b) => a - b);
  return Math.min(sorted.at(-1), CUT_FROM * at(sorted, 0.5));
}
function bar(low, high, most) { // SVG widths: the CSP blocks inline styles
  const part = (name, from, to) => (to > from ? `<svg class="${name}${to > most ? ' cut' : ''}" width="${(100 * (Math.min(to, most) - from) / most).toFixed(2)}%" aria-hidden="true"></svg>` : '');
  return part('low', 0, low) + (low < most ? part('high', low, high) : '');
}
const people = (g) => (g.people > 1 ? `${g.low.toFixed(2)}–${g.high.toFixed(2)}, ${g.people}\u00a0people` : '');
// Repeated sizes and models are hidden.
function row(g, before, cells) {
  const sameSize = before && sizeOf(before) === sizeOf(g), sameModel = sameSize && before.preset === g.preset && before.speed === g.speed;
  return `<tr class="${[sameSize ? 'same-size' : '', sameModel ? 'same-model' : ''].filter(Boolean).join(' ')}"><td class="size">${g.ow}×${g.oh}</td><th scope="row">${model(g.preset, g.speed)}</th>${cells}</tr>`;
}
// All cards: a row per resolution, model and system, with its modes together.
const ROWS = 8, MODES_SHOWN = 5;
function overview(groups, filters) {
  const cards = [...Map.groupBy(groups.toSorted(inListOrder), (g) => g.name).values()].map((own) => {
    const all = [...Map.groupBy(own, (g) => [sizeOf(g), g.preset, g.speed, g.os].join('|')).values()], sizes = new Set();
    let count = 0;
    for (const size of mostSharedSizes(own)) { // the most shared sizes that fit
      count += all.filter(([g]) => sizeOf(g) === size).length;
      if (sizes.size && count > ROWS) break;
      sizes.add(size);
    }
    const rows = all.filter(([g]) => sizes.has(sizeOf(g))).map((times) => {
      const shown = times.some(isNamed) ? times.filter(isNamed) : times.toSorted((a, b) => b.people - a.people).slice(0, MODES_SHOWN);
      return times.filter((g) => shown.includes(g));
    });
    return { own, rows, left: own.length - rows.flat().length, people: new Set(own.flatMap((g) => g.codes)).size, several: own.some((g) => g.people > 1) };
  });
  const range = (times) => [Math.min(...times.map((g) => g.typical)), Math.max(...times.map((g) => g.typical))];
  const most = longest(cards.flatMap((c) => c.rows.map((times) => range(times)[1])));
  const line = (several) => (times, i, rows) => row(times[0], rows[i - 1]?.[0], `<td class="system">${osName[times[0].os]}</td><td class="bar">${bar(...range(times), most)}</td><td class="modes">${times.map((g) =>
    `<span${g.people > 1 ? ` title="${people(g)}"` : several ? ' class="one"' : ''}><b>${g.typical.toFixed(2)}</b> <small>${modeName(g)}</small></span>`).join(' ')}</td>`);
  const ranges = cards.some((c) => c.rows.some((times) => times.length > 1));
  const legend = [ranges ? '<i class="amd"></i>Fastest mode <i class="high"></i>Slowest mode' : '', cards.some((c) => c.several) ? '<span class="one"><b>1.23</b> From one person only</span>' : ''].filter(Boolean).join(' ');
  return `${legend ? `<p class="legend">${legend}</p>\n` : ''}${cards.map(({ own, rows, left, people, several }) => {
    const link = address('/', filters, { gpu: own[0].name, rdna: '' }), name = escape(short(own[0].name));
    return `<section class="card"><h2><a href="${link}">${name}</a> <small>${rdnaName(own[0].gpu)}, ${countOf(people)}</small></h2>
<table class="list">
${rows.map(line(several)).join('\n')}
</table>${left ? `\n<p class="small"><a href="${link}">All ${own.length} times for ${name}</a></p>` : ''}</section>`;
  }).join('\n')}`;
}
// One card: a bar per time.
function list(groups, most) {
  return `<table class="list alone">
${groups.map((g, i) => row(g, groups[i - 1], `<td class="mode">${modeName(g)} <small>from ${g.rw}×${g.rh}</small></td><td class="system">${osName[g.os]}</td><td class="bar"><span>${bar(g.typical, g.typical, most)}<b>${g.typical.toFixed(2)}</b>${g.people > 1 ? ` <small>${people(g)}</small>` : ''}</span></td>`)).join('\n')}
</table>`;
}
// Each stage of some times, one of them open.
const BROKEN_DOWN = 12;
function breakdown(lines) {
  const some = lines.filter((l) => l.stages).slice(0, BROKEN_DOWN);
  return some.map((l, i) => {
    const each = Object.entries(JSON.parse(l.stages)), most = Math.max(...each.map(([, us]) => us)), sum = each.reduce((all, [, us]) => all + us, 0);
    return `<details class="stages" name="stages"${i ? '' : ' open'}><summary>${model(l.preset, l.speed)} ${l.ow}×${l.oh} ${modeName(l)}, ${osName[l.os]} <small>${sum} µs</small></summary>
<table>
${each.filter(([, us]) => us > 0).map(([name, us]) => `<tr><th scope="row">${STAGES[name]}</th><td class="n">${us} µs</td><td class="n">${Math.round(100 * us / sum)}%</td><td class="bar">${bar(us, us, most)}</td></tr>`).join('\n')}
</table></details>`;
  }).join('\n');
}
// The most shared sizes, the rest folded.
const FOLD_FROM = 12, SIZES = 4;
function times(groups, filters) {
  if (!filters.gpu) return overview(groups, filters);
  const sorted = groups.toSorted(inListOrder), most = longest(sorted.map((g) => g.typical));
  const sizes = new Set(mostSharedSizes(groups).slice(0, SIZES)), usualTimes = sorted.filter((g) => sizes.has(sizeOf(g)) && isNamed(g));
  if (sorted.length <= FOLD_FROM || usualTimes.length === 0 || usualTimes.length === sorted.length) return list(sorted, most);
  const rest = sorted.filter((g) => !usualTimes.includes(g));
  return `${list(usualTimes, most)}
<details class="rest"><summary>${rest.length} less common ${rest.length === 1 ? 'setting' : 'settings'}</summary>${list(rest, most)}</details>`;
}
function stagesOf(groups) {
  const shown = breakdown(groups.toSorted((a, b) => b.people - a.people || inListOrder(a, b)).filter((g) => g.stages).slice(0, BROKEN_DOWN).sort(inListOrder));
  return shown && `\n<h2>Every stage</h2>\n<p class="small">GPU time of each stage in one shared result, in µs (1000 µs are 1 ms).</p>\n${shown}`;
}
export function tablePage(groups, filters, versions = [], shown = groups) {
  const all = [...groups.values()], { os, rdna, gpu, model: preset, res, mode } = filters;
  const found = [...shown.values()].filter((g) => (!os || g.os === os) && (!rdna || rdnaName(g.gpu) === rdna) && (!gpu || g.name === gpu) && (!preset || g.preset === preset) &&
    (!res || sizeOf(g) === res) && (!mode || quality(g) === mode));
  const body = all.length === 0 ? '<p class="empty">Nobody has shared their times yet.</p>' : found.length === 0 ? '<p class="empty">Nothing matches. <a href="/">Show everything</a></p>' : times(found, filters);
  const more = !gpu || found.length === 0 ? '' : ` Shared by ${countOf(new Set(found.flatMap((g) => g.codes)).size)}.${found.some((g) => g.people > 1) ? ' With several people it is the median and the middle half.' : ''}`;
  return page(gpu ? `${short(gpu)}: d4r performance` : 'd4r performance', `${gpu ? `<p class="back"><a href="${address('/', filters, { gpu: '' })}">All cards</a></p>\n` : ''}<h1>DLSS times on ${escape(gpu ? short(gpu) : 'Radeon')}</h1>
<p class="lead">GPU time per frame in ms. Lower is better.${more}</p>
${all.length === 0 ? '' : `${gpu ? '' : generationPicker(all, filters)}
<div class="menus">${cardMenu('/', rdna ? all.filter((g) => rdnaName(g.gpu) === rdna) : all, filters)}${modelMenu('/', choicesOf(all), filters)}${settingMenus('/', usual(all, choicesOf(all), filters), filters)}${systemMenu('/', all, filters)}${versionMenu('/', versions, filters)}</div>`}
${body}${gpu ? stagesOf(found) : ''}${gpu ? `\n<p><a href="${address('/compare', {}, { a: gpu })}">Compare with another card</a></p>` : ''}
<h2>Add yours</h2>
<p>Press “Share my DLSS times” in OptiScaler's D4R tab.</p>`);
}

// Two cards, Radeon or NVIDIA, at the settings both have.
const NVIDIA_TIMES = Object.entries(NVIDIA.cards).flatMap(([name, times]) => Object.entries(times).flatMap(([preset, each]) => each.map((typical, i) => {
  const [ow, oh] = NVIDIA.outputs[i].split('x').map(Number);
  return { name, preset, ow, oh, rw: ow / 2, rh: oh / 2, typical, people: 0, nvidia: true };
})));
export const comparable = (all) => [...new Set(all.map((g) => g.name))].sort(inOrder).concat(Object.keys(NVIDIA.cards));
// For each resolution and model, one pair: in the same mode, on the same system if possible, the most shared. K may differ in mode.
export function pairs(first, second) {
  const key = (g) => `${sizeOf(g)}|${g.preset}`, others = Map.groupBy(second, key), found = [];
  for (const [setting, times] of Map.groupBy(first, key)) {
    const possible = times.flatMap((a) => (others.get(setting) ?? []).map((b) => ({ a, b, sameMode: quality(a) === quality(b), sameSystem: a.os === b.os, people: a.people + b.people,
      apart: Math.abs(a.ow / a.rw - b.ow / b.rw) }))).filter((p) => p.sameMode || p.a.preset === ANY_MODE);
    possible.sort((x, y) => y.sameMode - x.sameMode || (x.sameMode ? 0 : x.apart - y.apart) || y.sameSystem - x.sameSystem || y.people - x.people);
    if (possible.length) found.push(possible[0]);
  }
  return found.sort((x, y) => x.a.ow * x.a.oh - y.a.ow * y.a.oh || x.a.ow - y.a.ow || models.indexOf(x.a.preset) - models.indexOf(y.a.preset));
}
const less = (ratio) => `${Math.round(100 * (1 - Math.min(ratio, 1 / ratio)))}%`;
function versus(found) {
  const most = longest(found.flatMap(({ a, b }) => [a.typical, b.typical]));
  const line = (g, other, sameMode, first) => {
    const wins = g.typical < other.typical && less(g.typical / other.typical) !== '0%', notes = [g.speed === 'fast' ? 'fast' : '', sameMode ? '' : modeName(g), osName[g.os], g.people > 1 ? countOf(g.people) : ''].filter(Boolean).join(', ');
    const setting = `<th scope="rowgroup" rowspan="2">${g.ow}×${g.oh}${sameMode ? ` ${modeName(g)}` : ''}<span>${model(g.preset)}</span></th>`;
    return `<tr>${first ? setting : ''}<th scope="row"${wins ? ' class="wins"' : ''}>${escape(short(g.name))}</th><td class="less">${wins ? `<b>${less(g.typical / other.typical)}</b> less` : ''}</td><td class="bar ${g.nvidia ? 'nvidia' : 'amd'}"><span>${bar(g.typical, g.typical, most)}<b>${g.typical.toFixed(2)}</b>${notes ? ` <small>${notes}</small>` : ''}</span></td></tr>`;
  };
  return `<table class="versus">
${found.map(({ a, b, sameMode }) => `<tbody>${line(a, b, sameMode, true)}\n${line(b, a, sameMode, false)}</tbody>`).join('\n')}
</table>`;
}
export function comparePage(groups, { a, b }) {
  const all = [...groups.values(), ...NVIDIA_TIMES], names = comparable([...groups.values()]), filters = { a, b }, of = (name) => all.filter((g) => g.name === name);
  const pick = (name, label, other) => menu('/compare', label, name, names.filter((n) => n !== other).map((n) => [n, short(n)]), filters, []);
  const menus = `<div class="menus">${pick('a', 'Card 1', b)}${pick('b', 'Card 2', a)}</div>`;
  if (!a || !b) return page('Compare cards: d4r performance', `<h1>Compare two cards</h1>
<p class="lead">GPU time per frame of each DLSS model, where both cards have one.</p>
${menus}
<p class="empty">Pick ${a || b ? 'another card' : 'two cards'}.</p>`);
  const found = pairs(of(a), of(b)), ratio = Math.exp(found.reduce((sum, p) => sum + Math.log(p.a.typical / p.b.typical), 0) / found.length), [x, y] = [a, b].map((n) => escape(short(n)));
  const settings = `${found.length} ${found.length === 1 ? 'setting' : 'settings'}`;
  const verdict = less(ratio) === '0%' ? `Both take about as long, over ${settings}.` : `<strong>${ratio < 1 ? x : y}</strong> takes <strong>${less(ratio)} less time</strong> than ${ratio < 1 ? y : x}${found.length === 1 ? ', at one setting' : ` on average, over ${settings}`}.`;
  const notes = [found.some((p) => !p.sameMode) ? 'K takes about as long in every mode, so it is compared across modes.' : '',
    [a, b].some((n) => Object.hasOwn(NVIDIA.cards, n)) ? `NVIDIA: from its <a href="${NVIDIA.source}">DLSS guide</a>, not in game, Performance mode only.` : ''].filter(Boolean);
  const links = [a, b].filter((n) => !Object.hasOwn(NVIDIA.cards, n)).map((n) => `<a href="${address('/', {}, { gpu: n })}">All times for ${escape(short(n))}</a>`);
  return page(`${short(a)} vs ${short(b)}: d4r performance`, `<h1>${x} vs ${y}</h1>
<p class="lead">${found.length ? `${verdict} GPU time per frame in ms.` : 'GPU time per frame in ms.'}</p>
${menus}
${found.length ? versus(found) : '<p class="empty">Nobody has shared the same setting on both cards yet.</p>'}
${notes.length ? `<p class="small">${notes.join(' ')}</p>\n` : ''}${links.length ? `<p class="small links">${links.join(' ')}</p>` : ''}`);
}

const NOTES = {
  'slower-than-card': (l) => `<strong>${escape(PRESETS[l.preset])} is slower than usual for this card:</strong> ${ms(l.median)}, typically ${ms(l.typical)}.`,
};
export function reportPage(code, lines, hidden = false) {
  const sorted = [...lines].sort((a, b) => inOrder(b.build, a.build) ||
    Object.keys(PRESETS).indexOf(a.preset) - Object.keys(PRESETS).indexOf(b.preset) || a.ow * a.oh - b.ow * b.oh || b.rw - a.rw);
  const notes = sorted.flatMap((line) => line.notes.map((note) => `<li>${NOTES[note](line)}</li>`));
  const parts = Map.groupBy(sorted, (l) => [l.build, l.name, l.os, l.driver].join('|'));
  return page(`Report ${code}`, `<h1>Report <code>${code}</code></h1>
<p class="lead">Only visible with this link. Times in ms, lower is better.</p>
${hidden ? '<p><strong>Hidden from the public table.</strong> Wrong? Say so on <a href="https://github.com/countervolts/d4r/issues">GitHub</a>.</p>\n' : ''}${notes.length ? `<ul class="notes">${notes.join('')}</ul>` : ''}
${[...parts.values()].map((own) => `<h2>${escape(short(own[0].name))} <small>d4r ${escape(own[0].build)}, ${osName[own[0].os]}, ${escape(own[0].driver)}</small></h2>
<div class="wide"><table class="own">
<thead><tr><th>Model</th><th>Resolution</th><th class="n">Time</th><th class="n">Worst 1%</th><th class="n">Same card</th></tr></thead>
<tbody>
${own.map((l) => `<tr><td>${model(l.preset, l.speed)}</td><td>${resolution(l)}</td><td class="n strong">${l.median.toFixed(2)}</td><td class="n">${l.worst.toFixed(2)}</td><td class="n">${l.typical?.toFixed(2) ?? '–'}</td></tr>`).join('\n')}
</tbody></table></div>
${breakdown(own)}`).join('\n')}
<p class="small">Same card: typical time for this card, system, model and resolution.</p>`, { hidden: true });
}
export const missingPage = () => page('No report', `<h1>No report here</h1>
<p>Just shared? Reload in 20 seconds.</p>`, { hidden: true });
export const privacyPage = () => page('What is stored', `<h1>What is stored</h1>
<p class="lead">Nothing is sent unless you press “Share my DLSS times”.</p>
<ul>
<li>d4r version, system, card and driver</li>
<li>DLSS model, exact or fast, and resolution</li>
<li>GPU time, in total and per stage, worst 1% and number of frames</li>
<li>date and report code</li>
</ul>
<p>Not the game, your name, files, serial numbers or IP address.</p>
<h2>Your ID</h2>
<p>A random ID made on your PC, sent with each result. Only the report code made from it is stored.</p>
<h2>IP addresses</h2>
<p>Kept scrambled in memory for up to a day to stop spam, never saved. Cloudflare sees them too.</p>
<h2>Deleting</h2>
<p>Press “Delete my results” in the D4R tab. Lost your ID? Ask on <a href="https://github.com/countervolts/d4r/issues">GitHub</a> with your report code.</p>`);
