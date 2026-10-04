#!/usr/bin/env bash
set -e
cd "/home/gokul-p/Project/Main Project"
export PYTHONPATH="/home/gokul-p/Project/Main Project"
exec /home/gokul-p/anaconda3/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 4018 --workers 1
