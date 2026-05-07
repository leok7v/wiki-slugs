#!/usr/bin/env bash
# Reads vendor/data/documents (the txtai SQLite) and writes
# vendor/data/slugs.list -- one slug per line, UTF-8, in rowid order.
# rowid N corresponds to FAISS vector ID N-1 (txtai inserts in rowid order).
#
# Plain text on purpose: simple to inspect, simple for C to mmap and offset.

set -euo pipefail

DOCS="vendor/data/documents"
OUT="vendor/data/slugs.list"

if [[ ! -f "$DOCS" ]]; then
    echo "missing $DOCS -- run 'make download-data' first" >&2
    exit 1
fi

cols="$(/usr/bin/sqlite3 "$DOCS" 'PRAGMA table_info(documents);' | awk -F'|' '{print $2}' | tr '\n' ' ')"
echo "documents columns: $cols" >&2

if ! echo " $cols " | grep -q ' id '; then
    echo "expected an 'id' column on documents; got: $cols" >&2
    exit 2
fi

# `.mode list` + no separator => one column value per line. We strip embedded
# newlines defensively (Wikipedia slugs shouldn't contain them, but better safe).
echo "extracting slugs (a couple minutes for 6.5M rows)..." >&2

/usr/bin/sqlite3 -batch -noheader -bail "$DOCS" \
    "SELECT replace(replace(id, X'0a', ' '), X'0d', ' ') FROM documents ORDER BY rowid;" \
    > "$OUT"

n_lines=$(wc -l < "$OUT" | tr -d ' ')
n_bytes=$(stat -f%z "$OUT" 2>/dev/null || stat -c%s "$OUT")
echo "wrote $n_lines slugs ($n_bytes bytes) to $OUT" >&2
