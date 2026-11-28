#!/usr/bin/env python3
"""Refresh the cached Kaggle OAuth access token in ~/.kaggle/credentials.json.

The Kaggle CLI only auto-refreshes when the stored token is expired *and* the
refresh flow succeeds; when the refresh token rotation is interrupted the CLI
silently falls back to "Authentication required". This helper calls the same
`generate_access_token` endpoint the CLI uses and rewrites the credentials file
with the new token plus its real expiry, so CLI calls keep working.
"""
from __future__ import annotations

import datetime
import json
import os
import sys

CREDS = os.path.expanduser("~/.kaggle/credentials.json")


def main() -> int:
    import kagglesdk.kaggle_creds as kcmod
    from kagglesdk import KaggleClient

    with open(CREDS) as fh:
        creds = json.load(fh)

    client = KaggleClient()
    req = kcmod.GenerateAccessTokenRequest()
    req.refresh_token = creds["refresh_token"]
    req.api_version = kcmod.ApiVersion.API_VERSION_V1
    # Ask for the longest lifetime the API allows (default is 30 minutes).
    req.expiration_duration = datetime.timedelta(hours=12)
    resp = client.users.account_client.generate_access_token(req)

    ttl = resp.expires_in or 1800
    expires = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=ttl)
    creds["access_token"] = resp.token
    creds["access_token_expiration"] = expires.isoformat()
    if resp.user_name:
        creds["username"] = resp.user_name
    with open(CREDS, "w") as fh:
        json.dump(creds, fh, indent=2)
    print(f"token refreshed, valid for {ttl // 60} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
