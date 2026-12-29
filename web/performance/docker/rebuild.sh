#!/bin/sh
# Weekly: rebuilds the site on the newest Node 24 image, for its security fixes. If the new one does not answer, the
# previous one comes back. Touches only this site's container and images. FORCE=1 restarts it even when nothing is new.
set -eu
cd "$(dirname "$0")"
URL=${URL:-http://127.0.0.1:8083/}
image() { docker image inspect --format '{{.Id}}' "$1" 2>/dev/null || true; }
answers() {
    for _ in $(seq 15); do
        curl -fs --max-time 3 "$URL" 2>/dev/null | grep -q '<title>d4r performance</title>' && return 0
        sleep 1
    done
    return 1
}

old=$(image d4r-performance:latest)
older=$(image d4r-performance:previous)
docker compose build --pull --quiet
new=$(image d4r-performance:latest)
if [ "$new" = "$old" ] && [ "${FORCE:-0}" != 1 ]; then echo 'nothing new'; exit 0; fi
[ -z "$old" ] || docker image tag "$old" d4r-performance:previous
docker compose up -d --no-build --force-recreate
if answers; then
    echo "now running $(docker exec d4r-performance node --version)"
    # the image before the previous one: this site's own, and in use nowhere
    if [ -n "$older" ] && [ "$older" != "$old" ] && [ "$older" != "$new" ]; then docker image rm "$older" >/dev/null 2>&1 || true; fi
    exit 0
fi
echo 'the new version does not answer: going back' >&2
docker image tag "$old" d4r-performance:latest
docker compose up -d --no-build --force-recreate
exit 1
