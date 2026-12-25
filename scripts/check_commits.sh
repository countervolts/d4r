#!/bin/sh
# Refuses commits in RANGE that credit an AI agent as author, committer, co-author or generator (AGENTS.md).
# usage: check_commits.sh RANGE
log=$(git log --format='%h author %an <%ae>%n%h committer %cn <%ce>%n%w(0,0,10)%h %B' "$1") || exit 2
agent='claude (code|opus|sonnet|haiku|fable)|\bclaude <|@anthropic\.com|\b(codex|copilot|cursor ?agent|gemini|chatgpt|devin)\b|@openai\.com|@cursor\.com|@omp\.dev'
found=$(printf '%s\n' "$log" | grep -iE '^([0-9a-f]+ (author|committer) | *([0-9a-f]+ )?(co-authored-by:|.{0,4}generated (with|by) ))' | grep -iE "$agent") || exit 0
printf 'Commits must not credit an AI agent (AGENTS.md):\n%s\n' "$found"
exit 1
