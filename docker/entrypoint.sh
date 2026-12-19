#!/bin/sh
# Prepare the data, then serve. Every step skips the work already done, or is quick to redo:
# the first start takes a few minutes, a restart well under one.
set -e

ieka fetch --manifest manifest.toml --dest data/raw
ieka index data/raw
ieka load-machines
if [ "$IEKA_RETRIEVAL" != "bm25" ]; then
  ieka embed --store "$IEKA_STORE"
fi
exec ieka serve --host 0.0.0.0 --retrieval "$IEKA_RETRIEVAL" --store "$IEKA_STORE"
