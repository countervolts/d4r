# d4r.ayois.gay

A public table of the DLSS times shared from OptiScaler's D4R tab, and a report page per person. Node only, no packages.

- `lib.js`: result checks, report codes, pages. `server.js`: requests, limits, database.
- A new card or fast version needs a line in `isPossible` (`lib.js`).
- `docker/reports.sh list`, `hide CODE`, `show CODE`: manage the reports in the public table.
- `nvidia.json`: times from NVIDIA's DLSS Programming Guide.
- `gpus.json`: card names from libdrm's `amdgpu.ids` (MIT).
- `node --test test/`: tests. `node demo.js`: the site with made-up results.

## Deploy

Copy this folder to the server and run `docker compose up -d --build` in `docker/`. The results are in `data/`.

Once per server:

- `firewall.nft` to `/etc/d4r-performance/`
- `d4r-performance-firewall.service` to `/etc/systemd/system/`, then enable it
- `d4r-performance-rebuild.service` and `.timer` to `~/.config/systemd/user/`, then enable the timer

Never expose a development server through the tunnel.
