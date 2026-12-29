// For the site's owner, on the server (docker/reports.sh): list [text] shows every result with its report's code, hide and
// show take a report out of the public table and put it back. The table follows within a minute.
import { openDatabase } from './server.js';
import { gpuName } from './lib.js';

const [command, text = ''] = process.argv.slice(2);
const db = openDatabase(process.env.DATABASE ?? 'results.sqlite');
const code = text.split('/').pop().toLowerCase(); // a report's link works too
if (command === 'list') {
  const lines = db.prepare('SELECT results.*, hidden.code AS off FROM results LEFT JOIN hidden USING (code) ORDER BY day, code, preset').all().map((r) =>
    [r.day, r.code, r.off ? 'hidden' : 'public', `${gpuName(r.gpu)} (${r.os})`, `${r.preset} ${r.speed}`, `${r.rw}x${r.rh} -> ${r.ow}x${r.oh}`, `${r.median} ms`, r.build].join('  '));
  const found = lines.filter((line) => line.toLowerCase().includes(text.toLowerCase()));
  console.log(found.join('\n') || 'nothing found');
} else if (command === 'hide' || command === 'show') {
  if (!db.prepare('SELECT 1 FROM results WHERE code = ?').get(code)) { console.error('no report with that code'); process.exitCode = 1; }
  else {
    db.prepare(command === 'hide' ? 'INSERT OR IGNORE INTO hidden VALUES (?)' : 'DELETE FROM hidden WHERE code = ?').run(code);
    console.log(command === 'hide' ? `${code} is out of the public table` : `${code} is in the public table again`);
  }
} else { console.error('list [text] | hide CODE | show CODE'); process.exitCode = 1; }
db.close();
