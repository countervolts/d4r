// The site with made-up results: node demo.js
import { randomUUID } from 'node:crypto';
import { codeOf } from './lib.js';
import { createSite, openDatabase } from './server.js';
const db = openDatabase(':memory:');
const add = db.prepare(`INSERT OR REPLACE INTO results (code, build, os, gpu, driver, preset, speed, rw, rh, ow, oh, phase, frames, median, worst, day, stages)
  VALUES (?, ?, ?, ?, ?, ?, 'exact', ?, ?, ?, ?, 'start', 600, ?, ?, '2026-12-28', ?)`);
const SHARES = { K: { setup: 0.003, exposure: 0.012, input: 0.085, external_network_wait: 0.7, reconstruction: 0.2 },
  M: { prepare: 0.001, exposure: 0.005, input: 0.045, external_network_wait: 0.81, expansion: 0.028, reconstruction: 0.111 },
  L: { prepare: 0.001, exposure: 0.002, input: 0.197, external_network_wait: 0.543, expansion: 0.157, reconstruction: 0.068, downsample: 0.032 } };
const stagesOf = (preset, median) => JSON.stringify(Object.fromEntries(Object.entries(SHARES[preset]).map(([name, share]) => [name, Math.round(1000 * median * share)])));
const put = (code, build, os, gpu, preset, size, median) => add.run(code, build, os, gpu, os === 'linux' ? 'Mesa 26.3.2' : 'AMD 32.0.32015.7029',
  preset, ...size, Math.round(median * 1000) / 1000, Math.round(median * 1100) / 1000, os === 'linux' ? stagesOf(preset, median) : null);
const Q1440 = [1706, 960, 2560, 1440], Q2160 = [2560, 1440, 3840, 2160], P1440 = [1280, 720, 2560, 1440];
const cards = [['747e:ff', 'linux', 1.6], ['7480:cf', 'linux', 2.6], ['744c:c8', 'linux', 0.95], ['7550:c0', 'windows', 1.0], ['73df:c1', 'linux', 4.1]];
for (const [gpu, os, base] of cards)
  for (let n = 0, people = { '747e:ff': 9, '7480:cf': 1, '73df:c1': 2 }[gpu] ?? 6; n < people; ++n) {
    const code = codeOf(randomUUID()), own = 0.94 + 0.14 * Math.random();
    for (const [preset, times] of [['K', 1], ['M', 3.4], ['L', 5.4]])
      for (const [size, scale] of [[Q1440, 1], [Q2160, 2.2], [P1440, preset === 'K' ? 0.95 : 0.6]]) if (n < 5 || preset === 'K') put(code, '0.2.2', os, gpu, preset, size, base * times * scale * own);
  }
const mine = codeOf('00000000-0000-4000-8000-000000000000');
put(mine, '0.2.1', 'linux', '747e:ff', 'K', Q1440, 2.08);
for (const [preset, median] of [['K', 1.56], ['M', 5.54], ['L', 8.53]])
  put(mine, '0.2.2', 'linux', '747e:ff', preset, Q1440, median);
const port = Number(process.env.PORT ?? 8099);
createSite(db).listen(port, '127.0.0.1', () => console.log(`http://127.0.0.1:${port}/\nhttp://127.0.0.1:${port}/${mine}`));
