#!/bin/bash
# Double-click (or run: bash start.command) to start the Sound Object Machine.
cd "$(dirname "$0")"
source .venv/bin/activate
(sleep 3; open "http://127.0.0.1:8000") &
python server.py
