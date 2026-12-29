#!/bin/bash
# CTest milkctrl_keys_doc: the key tables in docs/guide/milk-CTRL.md are what `milk-CTRL --keys-markdown` prints.
# Usage: check_keys_doc.sh MILK_CTRL GUIDE_MD
set -u

norm() {
    # Normalize mdformat table-column padding and separator dash counts while
    # keeping headings, keys, and action descriptions verbatim.
    awk '
    /^[[:space:]]*$/ { next }
    /^\|[-| ]+\|$/ { print "|---|---|"; next }
    /^\|/ {
        gsub(/[[:space:]]*\|[[:space:]]*/, " | ")
        sub(/^ /, ""); sub(/ $/, "")
        print
        next
    }
    { print }
    '
}

if diff -u <(sed -n '/<!-- keys:begin -->/,/<!-- keys:end -->/{//!p}' "$2" | norm) \
           <("$1" --keys-markdown | norm); then
    exit 0
fi
echo "$2: key tables out of date; regenerate them with: $1 --keys-markdown" >&2
exit 1
