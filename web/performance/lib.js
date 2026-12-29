// What a result may hold, who it belongs to, and the pages. No I/O here.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';

export const PRESETS = {
  K: 'K (DLSS 4)', M: 'M (DLSS 4.5)', L: 'L (DLSS 4.5)', E: 'E (DLSS 3)', F: 'F (DLSS 3)',
  RR_D: 'Ray Reconstruction D', RR_E: 'Ray Reconstruction E', RR_F: 'Ray Reconstruction F',
};
export const SLOWER_THAN_CARD = 1.25; // against the typical time of the same card,
export const ENOUGH_PEOPLE = 5;       // once this many people make up that time
const GPUS = JSON.parse(readFileSync(new URL('./gpus.json', import.meta.url), 'utf8'));
const NVIDIA = JSON.parse(readFileSync(new URL('./nvidia.json', import.meta.url), 'utf8')); // K, L and M in Performance mode, by output size
const STYLE = createHash('sha256').update(readFileSync(new URL('./style.css', import.meta.url))).digest('hex').slice(0, 8); // a new style is a new address
const ALPHABET = '23456789abcdefghjkmnpqrstuvwxyz'; // no 0/o, 1/l/i
const ID = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/;
export const CODE = /^[2-9a-hjkmnp-z]{5}-[2-9a-hjkmnp-z]{4}-[2-9a-hjkmnp-z]{4}-[2-9a-hjkmnp-z]{5}$/;

export const isId = (id) => typeof id === 'string' && ID.test(id);
// The report's address: made from the private ID, which it does not reveal. The site stores the code only.
export function codeOf(id) {
  const hash = createHash('sha256').update('d4r-report:' + id).digest();
  const text = Array.from(hash.subarray(0, 18), (byte) => ALPHABET[byte % 31]).join('');
  return [text.slice(0, 5), text.slice(5, 9), text.slice(9, 13), text.slice(13)].join('-');
}

const whole = (v, low, high) => Number.isInteger(v) && v >= low && v <= high;
const time = (v) => typeof v === 'number' && Number.isFinite(v) && v >= 0.02 && v <= 1000;
const size = (v) => Array.isArray(v) && v.length === 2 && whole(v[0], 64, 16384) && whole(v[1], 64, 16384);
const FIELDS = ['v', 'ticket', 'id', 'build', 'os', 'gpu', 'driver', 'preset', 'speed', 'render', 'output', 'frames', 'median', 'worst'];
// A result as the plugin sends it, or null. Everything a page shows is a number or matches a narrow pattern.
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

// Chips amdgpu.ids does not name, or whose many revisions it names only in part.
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
// RDNA 2, 3 (with 3.5) or 4 from the PCI device, 0 for anything d4r does not run on (older cards, Instinct).
export function generation(pci) {
  const chip = parseInt(pci.slice(0, 4), 16), within = (low, high) => chip >= low && chip <= high;
  if (within(0x73a0, 0x73ff) || within(0x7420, 0x743f) || [0x13c0, 0x1435, 0x1506, 0x163f, 0x164d, 0x164e, 0x1681].includes(chip)) return 2;
  if (within(0x7440, 0x749f) || [0x1114, 0x150e, 0x1586, 0x15bf, 0x15c8, 0x1900, 0x1901, 0x1902].includes(chip)) return 3;
  return within(0x7550, 0x759f) ? 4 : 0;
}
// The same as people know it: RDNA 3.5 is in the newer laptop chips.
export const rdnaName = (pci) => `RDNA ${['1114', '150e', '1586', '1902'].includes(pci.slice(0, 4)) ? '3.5' : generation(pci)}`;
// Whether d4r can produce this result at all: a card it runs on, that system's driver, and a fast version only where a
// model has one. Follows the engine (Model::isFast(), MModel::isFast(), rr-f-fast): a new fast version needs a line here.
export function isPossible({ gpu, os, driver, preset, speed }) {
  const rdna = generation(gpu);
  if (!rdna || !knownName(gpu) || (os === 'windows' && !driver.startsWith('AMD '))) return false;
  if (speed === 'exact' || preset === 'RR_F') return true;
  if (preset === 'K') return os === 'windows' && rdna === 4;
  if (preset === 'M' || preset === 'L') return rdna === 4 || (os === 'windows' && rdna === 3);
  return false;
}
export function quality(r) {
  const ratio = r.ow / r.rw;
  for (const [name, want] of [['DLAA', 1], ['Quality', 1.5], ['Balanced', 1.724], ['Performance', 2], ['Ultra Performance', 3]])
    if (Math.abs(ratio - want) < 0.02 * want) return name;
  return `${ratio.toFixed(2)}x`;
}

// By mode, not by the exact render size: one game rounds 1440p Quality to 1705x960, another to 1706x960.
const groupKey = (r) => [gpuName(r.gpu), r.os, r.preset, r.speed, r.ow, r.oh, quality(r)].join('|');
const at = (sorted, share) => {
  const place = (sorted.length - 1) * share, low = Math.floor(place);
  return sorted[low] + (sorted[Math.min(low + 1, sorted.length - 1)] - sorted[low]) * (place - low);
};
const newer = (a, b) =>
  (a.day ?? '').localeCompare(b.day ?? '') || a.build.localeCompare(b.build, 'en', { numeric: true }) || b.median - a.median;
// One row per card and system for each model and resolution, from the first person on: how many people, their typical time
// (the median) and the middle half. Everyone counts once, with their newest result, whatever d4r version it came from.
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

// A person's own rows, with the typical time of the same card and what looks wrong.
export function readReport(rows, groups) {
  return rows.map((row) => {
    const { people = 0, typical: usual } = groups.get(groupKey(row)) ?? {}, typical = people > 1 ? usual : null; // alone, it would be their own time
    const notes = typical && people >= ENOUGH_PEOPLE && row.median > typical * SLOWER_THAN_CARD ? ['slower-than-card'] : [];
    return { ...row, name: gpuName(row.gpu), people, typical, notes };
  });
}

// --------------------------------------------------------------------------------------------------------------- pages
const escape = (v) => String(v).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
const ms = (v) => (v == null ? '–' : `${v.toFixed(2)} ms`);
const osName = { linux: 'Linux', windows: 'Windows' };
const model = (r) => escape(PRESETS[r.preset]) + (r.speed === 'fast' ? ' <small>fast</small>' : '');
const resolution = (r) => `${r.ow}×${r.oh} <small>${escape(quality(r))}, from ${r.rw}×${r.rh}</small>`;

function page(title, main, { hidden = false } = {}) {
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
${hidden ? '<meta name="robots" content="noindex">\n' : ''}<title>${escape(title)}</title>
<link rel="stylesheet" href="/style.css?${STYLE}">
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
// A menu of links, without a script: picking one opens the page with that filter and the others as they are.
function menu(path, label, name, values, filters, all = [['', 'All']]) {
  const chosen = filters[name], link = (value) => {
    const query = new URLSearchParams(Object.entries({ ...filters, [name]: value }).filter(([, v]) => v)).toString();
    return escape(query ? `${path}?${query}` : path);
  };
  const items = [...all, ...values].map(([value, text]) => `<li><a href="${link(value)}"${value === chosen ? ' aria-current="true"' : ''}>${escape(text)}</a></li>`);
  const shown = values.find(([value]) => value === chosen)?.[1] ?? 'All';
  return `<div class="menu"><span>${label}</span><details name="filter"><summary aria-label="${label}: ${escape(shown)}"><b>${escape(shown)}</b></summary><ul>${items.join('')}</ul></details></div>`;
}

// One bar per card for one model, output size and mode, fastest first. NVIDIA's own times exist in Performance mode only.
const sizeOf = (g) => `${g.ow}x${g.oh}`;
const area = (size) => size.split('x').reduce((a, b) => a * b, 1);
export function choicesOf(all) {
  const modes = ['DLAA', 'Quality', 'Balanced', 'Performance', 'Ultra Performance'], found = (get, more) => [...new Set([...all.map(get), ...more])];
  return {
    model: Object.keys(PRESETS).filter((p) => ['K', 'M', 'L'].includes(p) || all.some((g) => g.preset === p)),
    res: found(sizeOf, NVIDIA.outputs).sort((a, b) => area(a) - area(b)),
    mode: found(quality, ['Performance']).sort((a, b) => modes.indexOf(a) - modes.indexOf(b) || a.localeCompare(b)),
  };
}
export function chartBars(all, { os, rdna, gpu, model, res, mode }) {
  const preset = model || 'K', wanted = mode || 'Performance';
  const cards = all.filter((g) => g.preset === preset && quality(g) === wanted && (!os || g.os === os) && (!rdna || rdnaName(g.gpu) === rdna) && (!gpu || g.name === gpu));
  const people = (size) => cards.filter((g) => sizeOf(g) === size).reduce((sum, g) => sum + g.people, 0);
  const size = res || NVIDIA.outputs.reduce((best, next) => (people(next) > people(best) ? next : best), '2560x1440'), at = NVIDIA.outputs.indexOf(size);
  const radeon = cards.filter((g) => sizeOf(g) === size).map((g) => ({ name: g.name.replace('AMD Radeon ', ''), more: osName[g.os] + (g.speed === 'fast' ? ', fast' : ''), time: g.typical, people: g.people }));
  const nvidia = wanted === 'Performance' && at >= 0 ? Object.entries(NVIDIA.cards).map(([name, times]) => ({ name, time: times[preset][at], nvidia: true })) : [];
  return { preset, size, mode: wanted, radeon: radeon.length, nvidia: nvidia.length, bars: [...radeon, ...nvidia].sort((a, b) => a.time - b.time) };
}
function chart(found) {
  const { bars, radeon, nvidia } = found, most = Math.max(...bars.map((b) => b.time));
  const row = (b) => { // the widths are SVG attributes, as the page allows no inline style; the second rect squares the start
    const width = `${(100 * b.time / most).toFixed(2)}%`, who = b.nvidia ? 'NVIDIA' : `${b.more}, ${b.people} ${b.people === 1 ? 'person' : 'people'}`;
    return `<li class="${b.nvidia ? 'nvidia' : 'amd'}" title="${escape(`${b.name}: ${ms(b.time)} (${who})`)}"><span>${escape(b.name)}${b.nvidia ? '' : ` <small>${escape(b.more)}</small>`}</span><svg height="16" aria-hidden="true"><rect width="${width}" height="16" rx="4"/><rect width="4" height="16"/></svg><b>${ms(b.time)}</b></li>`;
  };
  const notes = [radeon ? '' : 'No Radeon times for this yet.',
    nvidia ? `NVIDIA: from its <a href="${NVIDIA.source}">DLSS guide</a>, measured outside a game.` : found.mode === 'Performance' ? 'NVIDIA has no times for this resolution.' : 'NVIDIA only publishes Performance mode.'].filter(Boolean);
  return `<section><h2>${escape(PRESETS[found.preset])}, ${escape(found.size.replace('x', '×'))}, ${escape(found.mode)}</h2>
${bars.length ? `${radeon && nvidia ? '<p class="legend"><i class="amd"></i>AMD with d4r <i class="nvidia"></i>NVIDIA</p>\n' : ''}<ol class="bars">\n${bars.map(row).join('\n')}\n</ol>` : ''}
<p class="small">${notes.join(' ')}</p></section>`;
}

const cardMenus = (path, all, versions, filters) => {
  const cards = [...new Set(all.map((g) => g.name))].sort((a, b) => a.localeCompare(b, 'en', { numeric: true })), generations = [...new Set(all.map((g) => rdnaName(g.gpu)))].sort();
  return menu(path, 'System', 'os', Object.keys(osName).filter((name) => all.some((g) => g.os === name)).map((name) => [name, osName[name]]), filters) +
    menu(path, 'Generation', 'rdna', generations.map((g) => [g, g]), filters) + menu(path, 'Card', 'gpu', cards.map((c) => [c, c.replace('AMD Radeon ', '')]), filters) +
    menu(path, 'd4r version', 'd4r', versions.map((v) => [v, v]), filters);
};
const modelMenus = (path, choices, filters, any) => menu(path, 'Model', 'model', choices.model.map((p) => [p, PRESETS[p]]), filters, any) +
  menu(path, 'Resolution', 'res', choices.res.map((r) => [r, r.replace('x', '×')]), filters, any) + menu(path, 'Mode', 'mode', choices.mode.map((m) => [m, m]), filters, any);

// groups: everything, for the menus; shown: the same from one d4r version, when the filter names one
export function chartsPage(groups, filters, versions = [], shown = groups) {
  const all = [...groups.values()], choices = choicesOf(all), found = chartBars([...shown.values()], filters);
  return page('d4r charts', `<h1>DLSS times by card</h1>
<p class="lead">GPU time per frame. Lower is better.</p>
<div class="menus">${modelMenus('/charts', { ...choices, model: ['K', 'M', 'L'] }, { ...filters, model: found.preset, res: found.size, mode: found.mode }, [])}${cardMenus('/charts', all, versions, filters)}</div>
${chart(found)}`);
}
export function tablePage(groups, filters, versions = [], shown = groups) {
  const all = [...groups.values()], { os, rdna, gpu, model: preset, res, mode } = filters, order = Object.keys(PRESETS), choices = choicesOf(all);
  const rows = [...shown.values()].filter((g) => (!os || g.os === os) && (!rdna || rdnaName(g.gpu) === rdna) && (!gpu || g.name === gpu) && (!preset || g.preset === preset) &&
    (!res || sizeOf(g) === res) && (!mode || quality(g) === mode)).sort((a, b) =>
    a.name.localeCompare(b.name, 'en', { numeric: true }) || a.os.localeCompare(b.os) || order.indexOf(a.preset) - order.indexOf(b.preset) ||
    a.speed.localeCompare(b.speed) || a.ow * a.oh - b.ow * b.oh || b.rw - a.rw);
  const body = rows.length === 0
    ? `<p class="empty">${all.length === 0 ? 'Nobody has shared their times yet.' : 'Nothing matches.'}</p>`
    : `<div class="wide"><table>
<thead><tr><th>Card</th><th>Model</th><th>Resolution</th><th class="n">Typical</th><th class="n">Middle half</th><th class="n">People</th></tr></thead>
<tbody>
${rows.map((g) => `<tr><td>${escape(g.name)} <small>${osName[g.os]}</small></td><td>${model(g)}</td><td>${resolution(g)}</td><td class="n strong">${ms(g.typical)}</td><td class="n">${g.people > 1 ? `${g.low.toFixed(2)}–${g.high.toFixed(2)}` : '–'}</td><td class="n">${g.people}</td></tr>`).join('\n')}
</tbody></table></div>`;
  return page('d4r performance', `<h1>DLSS times on Radeon</h1>
<p class="lead">GPU time per frame. Lower is better.</p>
${all.length === 0 ? '' : `<div class="menus">${cardMenus('/', all, versions, filters)}${modelMenus('/', choices, filters)}</div>`}
${body}
<h2>Add yours</h2>
<p>Press “Share my DLSS times” in OptiScaler's D4R tab. Needs the next d4r version.</p>`);
}

const NOTES = {
  'slower-than-card': (l) => `<strong>${escape(PRESETS[l.preset])} is slower than usual for this card:</strong> ${ms(l.median)}, typically ${ms(l.typical)}.`,
};
export function reportPage(code, lines, hidden = false) {
  const sorted = [...lines].sort((a, b) => b.build.localeCompare(a.build, 'en', { numeric: true }) ||
    Object.keys(PRESETS).indexOf(a.preset) - Object.keys(PRESETS).indexOf(b.preset) || a.ow * a.oh - b.ow * b.oh || b.rw - a.rw);
  const notes = sorted.flatMap((line) => line.notes.map((note) => `<li>${NOTES[note](line)}</li>`));
  const versions = [...new Set(sorted.map((l) => l.build))];
  return page(`Report ${code}`, `<h1>Report <code>${code}</code></h1>
<p class="lead">Only people with this link can see this. Lower is better.</p>
${hidden ? '<p><strong>Hidden from the public table.</strong> Wrong? Say so on <a href="https://github.com/countervolts/d4r/issues">GitHub</a>.</p>\n' : ''}${notes.length ? `<ul class="notes">${notes.join('')}</ul>` : ''}
${versions.map((build) => { const own = sorted.filter((l) => l.build === build); return `<h2>d4r ${escape(build)}</h2>
<div class="wide"><table>
<thead><tr><th>Card and driver</th><th>Model</th><th>Resolution</th><th class="n">Time</th><th class="n">Worst 1%</th><th class="n">Same card</th></tr></thead>
<tbody>
${own.map((l) => `<tr><td>${escape(l.name)} <small>${osName[l.os]}, ${escape(l.driver)}</small></td><td>${model(l)}</td><td>${resolution(l)}</td><td class="n strong">${ms(l.median)}</td><td class="n">${ms(l.worst)}</td><td class="n">${ms(l.typical)}</td></tr>`).join('\n')}
</tbody></table></div>`; }).join('\n')}
<p class="small">Same card: the typical time of everyone with this card, system, model and resolution.</p>`, { hidden: true });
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
<p>A random ID is made on your PC the first time you share, and sent with each result. The site only keeps the report code made from it. The link to your report can't delete anything.</p>
<h2>IP addresses</h2>
<p>Kept scrambled in memory for up to a day to stop spam, never saved. Cloudflare sees them too.</p>
<h2>Deleting</h2>
<p>Press “Delete my results” in the D4R tab. Lost your ID? Ask on <a href="https://github.com/countervolts/d4r/issues">GitHub</a> with your report code.</p>`);
