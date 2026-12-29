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
// The checked result, or null.
export function readResult(body) {
  if (body === null || typeof body !== 'object' || Array.isArray(body)) return null;
  if (Object.keys(body).length !== FIELDS.length || !FIELDS.every((name) => Object.hasOwn(body, name))) return null;
  const { id, build, os, gpu, driver, preset, speed, render, output, frames, median, worst } = body;
  const text = (v, pattern) => typeof v === 'string' && pattern.test(v);
  if (body.v !== 2 || !text(body.ticket, /^[0-9A-Za-z._-]{20,80}$/) || !isId(id) || !text(build, /^[0-9A-Za-z][0-9A-Za-z.+_-]{0,39}$/) || !['linux', 'windows'].includes(os) ||
      !text(gpu, /^[0-9a-f]{4}:[0-9a-f]{2}$/) || !text(driver, /^(Mesa|AMD) [0-9][0-9A-Za-z.+~_-]{0,31}$/) ||
      typeof preset !== 'string' || !Object.hasOwn(PRESETS, preset) || !['exact', 'fast'].includes(speed) ||
      !size(render) || !size(output) || render[0] > output[0] || render[1] > output[1] ||
      !whole(frames, 100, 1000000) || !time(median) || !time(worst) || worst < median) return null;
  const round = (v) => Math.round(v * 1000) / 1000;
  return { code: codeOf(id), build, os, gpu, driver, preset, speed, rw: render[0], rh: render[1], ow: output[0], oh: output[1],
           frames, median: round(median), worst: round(worst) };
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
    groups.set(key, { ...group, people: sorted.length, typical: at(sorted, 0.5), low: at(sorted, 0.25), high: at(sorted, 0.75) });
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
<header><a href="/">d4r performance</a><nav><a href="/charts">Charts</a><a href="https://github.com/countervolts/d4r">d4r on GitHub</a><a href="/privacy">What is stored</a></nav></header>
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
  const cards = all.filter((g) => g.preset === preset && quality(g) === wanted && (!os || g.os === os) && (!rdna || rdnaName(g.gpu) === rdna) && (!gpu || g.name === gpu));
  const people = (size) => cards.filter((g) => sizeOf(g) === size).reduce((sum, g) => sum + g.people, 0);
  const size = res || NVIDIA.outputs.reduce((best, next) => (people(next) > people(best) ? next : best), '2560x1440'), at = NVIDIA.outputs.indexOf(size);
  const radeon = cards.filter((g) => sizeOf(g) === size).map((g) => ({ name: short(g.name), more: osName[g.os] + (g.speed === 'fast' ? ', fast' : ''), os: osName[g.os], speed: g.speed, time: g.typical, people: g.people }));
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
  const most = Math.max(...shown.flatMap((c) => [...c.systems.values()].flatMap((times) => Object.values(times).map((b) => b.time))));
  const cell = (p, b) => { // SVG widths: the CSP blocks inline styles
    if (!b) return `<td class="${p}"><i>–</i></td>`;
    const who = b.nvidia ? 'NVIDIA' : `${b.more}, ${b.people} ${b.people === 1 ? 'person' : 'people'}`;
    return `<td class="${p}"><span title="${escape(`${b.name}, ${p}: ${ms(b.time)} (${who})`)}"><svg width="${(100 * b.time / most).toFixed(2)}%" aria-hidden="true"></svg><b>${b.time.toFixed(2)}</b>${b.speed === 'fast' ? ' <small>fast</small>' : ''}</span></td>`;
  };
  const rows = (c) => [...c.systems].sort(([x], [y]) => x.localeCompare(y)).map(([system, times], i) =>
    `<tr>${i ? '' : `<th scope="rowgroup" rowspan="${c.systems.size}">${escape(c.name)}</th>`}<th scope="row">${system}</th>${COMPARED.map((p) => cell(p, times[p])).join('')}</tr>`).join('\n');
  const notes = [radeon.length ? '' : 'No Radeon times for this yet.',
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
// A row per card, resolution, mode and system, with its times by model.
function settingsOf(groups) {
  const rows = new Map();
  for (const g of [...groups].sort((a, b) => newestCardsFirst(a, b) || a.ow * a.oh - b.ow * b.oh || a.ow - b.ow || scaleOf(quality(a)) - scaleOf(quality(b)) || a.os.localeCompare(b.os))) {
    const key = [g.name, g.ow, g.oh, quality(g), g.os].join('|');
    if (!rows.has(key)) rows.set(key, { ...g, mode: quality(g), people: 0, times: [] });
    rows.get(key).times.push(g); rows.get(key).people += g.people;
  }
  return [...rows.values()];
}
const isNamed = (r) => Object.hasOwn(MODES, r.mode);
const mostShared = (a, b) => b.people - a.people || b.times.length - a.times.length || isNamed(b) - isNamed(a) || isCommon(sizeOf(b)) - isCommon(sizeOf(a));
function table(rows, presets, filters) {
  const alone = filters.gpu !== '';
  const time = (g, both) => {
    const notes = [both || g.speed === 'fast' ? g.speed : '', alone && g.people > 1 ? `${g.low.toFixed(2)}–${g.high.toFixed(2)}` : '', alone && g.people > 1 ? `${g.people}\u00a0people` : ''].filter(Boolean);
    return `<span><b>${g.typical.toFixed(2)}</b>${notes.length ? ` <small>${notes.join(', ')}</small>` : ''}</span>`;
  };
  // all cards: exact or fast, the most shared
  const cell = (found, times = alone ? found : found.sort((a, b) => b.people - a.people || a.speed.localeCompare(b.speed)).slice(0, 1)) => `<td>${times.length ? times.sort((a, b) => a.speed.localeCompare(b.speed)).map((g) => time(g, times.length > 1)).join('') : '<i>–</i>'}</td>`;
  const line = (r, i, list) => { // same-size, same-mode: hidden repeats on a card's page
    const before = alone && list[i - 1], sameSize = before && sizeOf(before) === sizeOf(r), sameMode = sameSize && before.mode === r.mode;
    const name = alone ? '' : `<a href="${address('/', filters, { gpu: r.name, rdna: '' })}">${escape(short(r.name))}</a> `;
    return `<tr${sameMode ? ' class="same-mode"' : sameSize ? ' class="same-size"' : ''}><th scope="row"><div class="setting">${name}<span>${r.ow}×${r.oh}</span> <span>${escape(r.mode)}${alone ? ` <small>from ${r.rw}×${r.rh}</small>` : ''}</span> <span>${osName[r.os]}</span></div></th>${presets.map((p) => cell(r.times.filter((g) => g.preset === p))).join('')}</tr>`;
  };
  const parts = alone ? [['', rows]] : [...Map.groupBy(rows, (r) => rdnaName(r.gpu))];
  return `<div${presets.length > 4 ? ' class="many"' : ''}><table class="times ${alone ? 'alone' : 'cards-table'}">
<thead><tr><th><span class="unseen">Setting</span></th>${presets.map((p) => `<th scope="col">${model(p)}</th>`).join('')}</tr></thead>
${parts.map(([rdna, own]) => `<tbody>
${alone ? '' : `<tr class="part"><th colspan="${presets.length + 1}" scope="rowgroup">${rdna}</th></tr>\n`}${own.map(line).join('\n')}
</tbody>`).join('\n')}
</table></div>`;
}
// All cards: the most shared setting of each. One card: the most shared sizes, the rest folded.
const FOLD_FROM = 12, SIZES = 4;
function times(groups, filters) {
  const presets = Object.keys(PRESETS).filter((p) => groups.some((g) => g.preset === p)), rows = settingsOf(groups);
  if (!filters.gpu) return table([...Map.groupBy(rows, (r) => r.name).values()].map((own) => own.toSorted(mostShared)[0]), presets, filters);
  const sizes = new Set(mostSharedSizes(groups).slice(0, SIZES)), usualRows = rows.filter((r) => sizes.has(sizeOf(r)) && isNamed(r));
  if (rows.length <= FOLD_FROM || usualRows.length === 0 || usualRows.length === rows.length) return table(rows, presets, filters);
  const rest = rows.filter((r) => !usualRows.includes(r));
  return `${table(usualRows, presets, filters)}
<details class="rest"><summary>${rest.length} less common ${rest.length === 1 ? 'setting' : 'settings'}</summary>${table(rest, presets, filters)}</details>`;
}
export function tablePage(groups, filters, versions = [], shown = groups) {
  const all = [...groups.values()], { os, rdna, gpu, model: preset, res, mode } = filters;
  const found = [...shown.values()].filter((g) => (!os || g.os === os) && (!rdna || rdnaName(g.gpu) === rdna) && (!gpu || g.name === gpu) && (!preset || g.preset === preset) &&
    (!res || sizeOf(g) === res) && (!mode || quality(g) === mode));
  const body = all.length === 0 ? '<p class="empty">Nobody has shared their times yet.</p>' : found.length === 0 ? '<p class="empty">Nothing matches. <a href="/">Show everything</a></p>' : times(found, filters);
  const more = gpu ? (found.some((g) => g.people > 1) ? ' With several people it is the median and the middle half.' : '') : ' Each card shows its most shared setting. Pick a card for the rest.';
  return page(gpu ? `${short(gpu)}: d4r performance` : 'd4r performance', `${gpu ? `<p class="back"><a href="${address('/', filters, { gpu: '' })}">All cards</a></p>\n` : ''}<h1>DLSS times on ${escape(gpu ? short(gpu) : 'Radeon')}</h1>
<p class="lead">GPU time per frame in ms. Lower is better.${more}</p>
${all.length === 0 ? '' : `${gpu ? '' : generationPicker(all, filters)}
<div class="menus">${cardMenu('/', rdna ? all.filter((g) => rdnaName(g.gpu) === rdna) : all, filters)}${modelMenu('/', choicesOf(all), filters)}${settingMenus('/', usual(all, choicesOf(all), filters), filters)}${systemMenu('/', all, filters)}${versionMenu('/', versions, filters)}</div>`}
${body}
<h2>Add yours</h2>
<p>Press “Share my DLSS times” in OptiScaler's D4R tab. Needs the next d4r version.</p>`);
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
</tbody></table></div>`).join('\n')}
<p class="small">Same card: typical time for this card, system, model and resolution.</p>`, { hidden: true });
}
export const missingPage = () => page('No report', `<h1>No report here</h1>
<p>Just shared? Reload in 15 seconds.</p>`, { hidden: true });
export const privacyPage = () => page('What is stored', `<h1>What is stored</h1>
<p class="lead">Nothing is sent unless you press “Share my DLSS times”.</p>
<ul>
<li>d4r version, system, card and driver</li>
<li>DLSS model, exact or fast, and resolution</li>
<li>GPU time, worst 1% and number of frames</li>
<li>date and report code</li>
</ul>
<p>Not the game, your name, files, serial numbers or IP address.</p>
<h2>Your ID</h2>
<p>A random ID made on your PC, sent with each result. Only the report code made from it is stored.</p>
<h2>IP addresses</h2>
<p>Kept scrambled in memory for up to a day to stop spam, never saved. Cloudflare sees them too.</p>
<h2>Deleting</h2>
<p>Press “Delete my results” in the D4R tab. Lost your ID? Ask on <a href="https://github.com/countervolts/d4r/issues">GitHub</a> with your report code.</p>`);
