#!/usr/bin/env bash
set -e
cd "/home/gokul-p/Project/Main Project/frontend"
export NODE_ENV=production
exec /home/gokul-p/.nvm/versions/node/v22.21.1/bin/node ./node_modules/next/dist/bin/next start -H 127.0.0.1 -p 4017
