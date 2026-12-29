# d4r.ayois.gay

Takes the DLSS times people choose to share from d4r's tab in OptiScaler, and shows them: a public table per card, and a
report page for each person. Node's own modules only, no packages, no scripts in the pages.

- `lib.js`: what a result may hold, the report's code, the pages. `server.js`: requests, limits, the database.
- A result needs a ticket from `POST /api/start` that is at least 10 seconds old, a card d4r runs on, and a speed the model
  has there (`isPossible` in `lib.js`: a new fast version or card needs a line). That stops junk, not a careful fake.
- `docker/reports.sh list`, then `hide CODE` or `show CODE`: takes a report out of the public table, or puts it back.
- `nvidia.json`: K, L and M per GeForce card in Performance mode, from NVIDIA's DLSS Programming Guide (address inside).
- `gpus.json`: card names by PCI device and revision, from libdrm's `amdgpu.ids` (MIT).
- `node --test test/` runs the tests; `node demo.js` shows the site with made-up results.

Deploy: copy this folder to the server and run, in `docker/`, `docker compose up -d --build`. The results are in `data/`.

On the server, once: `firewall.nft` goes to `/etc/d4r-performance/` and `d4r-performance-firewall.service` to
`/etc/systemd/system/` (enable it), which keep the container from connecting to anything. `d4r-performance-rebuild.service`
and `.timer` go to `~/.config/systemd/user/` (enable the timer): a rebuild every Monday for Node's security fixes.

Never expose a development server through the tunnel.
