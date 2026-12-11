"""Upload files to Google Drive using the OAuth credentials made once by scripts/drive_auth.py.

Credentials come from environment variables, never from the repo:
  GDRIVE_CLIENT_ID, GDRIVE_CLIENT_SECRET, GDRIVE_REFRESH_TOKEN
On Kaggle the notebook copies them from Kaggle Secrets.

python scripts/drive_upload.py --folder MicroPathMamba/phase1 runs.zip log.txt

The scope is drive.file: this app sees only the files and folders it created itself,
not the rest of your Drive. Folders in --folder are created on first use.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SCOPES = ["https://www.googleapis.com/auth/drive.file"]
FOLDER_MIME = "application/vnd.google-apps.folder"


def service():
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    try:
        creds = Credentials(None, refresh_token=os.environ["GDRIVE_REFRESH_TOKEN"],
                            client_id=os.environ["GDRIVE_CLIENT_ID"],
                            client_secret=os.environ["GDRIVE_CLIENT_SECRET"],
                            token_uri="https://oauth2.googleapis.com/token", scopes=SCOPES)
    except KeyError as e:
        sys.exit(f"missing environment variable {e}; run scripts/drive_auth.py once and store its output as secrets")
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def folder_id(svc, path: str) -> str:
    parent = "root"
    for name in [p for p in path.split("/") if p]:
        q = (f"name = '{name}' and mimeType = '{FOLDER_MIME}' and '{parent}' in parents and trashed = false")
        hits = svc.files().list(q=q, fields="files(id)", spaces="drive").execute()["files"]
        parent = hits[0]["id"] if hits else svc.files().create(
            body={"name": name, "mimeType": FOLDER_MIME, "parents": [parent]}, fields="id").execute()["id"]
    return parent


def upload(svc, path: Path, parent: str) -> str:
    """Upload, replacing a file of the same name in the folder (re-running a session overwrites)."""
    from googleapiclient.http import MediaFileUpload
    media = MediaFileUpload(str(path), resumable=True, chunksize=32 * 2**20)
    q = f"name = '{path.name}' and '{parent}' in parents and trashed = false"
    old = svc.files().list(q=q, fields="files(id)").execute()["files"]
    if old:
        req = svc.files().update(fileId=old[0]["id"], media_body=media, fields="id, webViewLink")
    else:
        req = svc.files().create(body={"name": path.name, "parents": [parent]}, media_body=media,
                                 fields="id, webViewLink")
    resp = None
    while resp is None:
        status, resp = req.next_chunk(num_retries=5)
        if status:
            print(f"  {path.name}: {status.progress():.0%}", flush=True)
    return resp["webViewLink"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--folder", default="MicroPathMamba", help="Drive folder path, e.g. MicroPathMamba/phase1")
    a = ap.parse_args()
    svc = service()
    parent = folder_id(svc, a.folder)
    for f in map(Path, a.files):
        if not f.is_file():
            print(f"skip {f}: not a file"); continue
        print(f"uploading {f} ({f.stat().st_size / 2**20:.1f} MB) -> Drive:{a.folder}/", flush=True)
        print("  done:", upload(svc, f, parent), flush=True)


if __name__ == "__main__":
    main()
