"""One-time Google Drive sign-in. Run on your own computer (not on Kaggle):

  pip install google-auth-oauthlib
  python scripts/drive_auth.py --client-secret ~/Downloads/client_secret_XXXX.json

A browser window opens; sign in and allow access. The script prints three values.
Store each one as a Kaggle Secret with exactly the printed name. Never commit them.
"""
import argparse
import json

from google_auth_oauthlib.flow import InstalledAppFlow

ap = argparse.ArgumentParser()
ap.add_argument("--client-secret", required=True, help="OAuth client JSON (Desktop app) from Google Cloud Console")
a = ap.parse_args()

flow = InstalledAppFlow.from_client_secrets_file(a.client_secret, ["https://www.googleapis.com/auth/drive.file"])
creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
cfg = json.load(open(a.client_secret))
cfg = cfg.get("installed") or cfg.get("web")
print("\nAdd these three Kaggle Secrets (Add-ons > Secrets), names exactly as shown:\n")
print("GDRIVE_CLIENT_ID     ", cfg["client_id"])
print("GDRIVE_CLIENT_SECRET ", cfg["client_secret"])
print("GDRIVE_REFRESH_TOKEN ", creds.refresh_token)
