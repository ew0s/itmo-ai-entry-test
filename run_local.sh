#!/usr/bin/env bash
set -e
python -m src.scrape_itmo
python -m src.build_index
python -m src.bot
