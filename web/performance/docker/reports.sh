#!/bin/sh
# ./reports.sh list [text] | hide CODE | show CODE: see admin.js
exec docker exec d4r-performance node admin.js "$@"
