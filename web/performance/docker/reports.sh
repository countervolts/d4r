#!/bin/sh
# list [text] | hide CODE | show CODE
exec docker exec d4r-performance node admin.js "$@"
