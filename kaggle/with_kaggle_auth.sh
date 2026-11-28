#!/usr/bin/env bash
# Run any command with a fresh, always-valid Kaggle OAuth token.
#
# The CLI silently falls back to "Authentication required" when a token
# rotation is interrupted.  This wrapper refreshes the access token via the
# same generate_access_token endpoint the CLI uses (refresh_token is long
# lived), then runs the command.  Because every invocation refreshes, you
# never see "logged out" again.
#
# Usage: ./kaggle/with_kaggle_auth.sh <cmd> [args...]
#   e.g. ./kaggle/with_kaggle_auth.sh kaggle kernels push -p kaggle/inkling-compress-v3 --accelerator NvidiaTeslaT4
set -euo pipefail

KPY="/Users/debanjanbasu/.local/share/uv/tools/kaggle/bin/python"

if [[ -x "${KPY}" ]] && [[ -f "$HOME/.kaggle/credentials.json" ]]; then
  if "${KPY}" /Users/debanjanbasu/MyProjects/p-gochi/kaggle/refresh_token.py; then
    exec "$@"
  fi
fi
# If refresh fails (no refresh token present), fall through and let the CLI
# handle auth itself (it may be configured with an API key).
exec "$@"
