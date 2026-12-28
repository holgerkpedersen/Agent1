# YouTube transcript pipeline — Google OAuth setup

The `youtube_transcript` package transcribes a YouTube video. It tries the
cheapest source first:

1. **Captions** — yt-dlp fetches the video's own subtitles (no credentials).
2. **Local speech recognition** — if there are no captions, it downloads the
   audio and transcribes it with `faster-whisper` on your own machine.
3. **Google Cloud Speech-to-Text** — opt-in via `--engine google`.

Only the third path needs Google authentication, and it is a **one-time**
setup: after the first login, your Google tokens are cached on disk and every
later run reuses them silently. You never log in again.

## One-time Google Cloud setup

1. Go to the [Google Cloud Console](https://console.cloud.google.com/) and
   select (or create) a project.
2. Enable the **Cloud Speech-to-Text API** for that project
   (APIs & Services → Library → "Cloud Speech-to-Text API" → Enable).
3. Configure the OAuth consent screen (if you have not already):
   APIs & Services → OAuth consent screen → External (or Internal).
   - Fill in the app name and your email.
   - Add the scope `https://www.googleapis.com/auth/cloud-platform`
     (the tool requests exactly this scope).
   - Do not publish the app — leave it in "Testing" and add yourself as a
     test user.
4. Create an **OAuth client ID**:
   APIs & Services → Credentials → Create Credentials → OAuth client ID.
   - Application type: **Desktop app** (the tool opens a browser and receives
     the code on a local loopback port, so a desktop client is the right type).
   - Name: anything, e.g. `youtube-transcript`.
   - Click **Create** and copy the **Client ID** and **Client secret**.

## Provide the credentials

The tool reads the OAuth client ID/secret from either environment variables
or a config file. Environment variables win:

```bash
# Windows (cmd)
set GOOGLE_OAUTH_CLIENT_ID=your-client-id.apps.googleusercontent.com
set GOOGLE_OAUTH_CLIENT_SECRET=your-client-secret

# Windows (PowerShell)
$env:GOOGLE_OAUTH_CLIENT_ID = "your-client-id.apps.googleusercontent.com"
$env:GOOGLE_OAUTH_CLIENT_SECRET = "your-client-secret"
```

Or create `~/.youtube_transcript/config.json` (outside the repo — never
commit it):

```json
{
  "client_id": "your-client-id.apps.googleusercontent.com",
  "client_secret": "your-client-secret"
}
```

## First run — one-time login

```bash
python -m youtube_transcript https://www.youtube.com/watch?v=FD6i0htqLew --engine google
```

The first run opens your browser, asks you to authorize with your Google
account, and the tool catches the callback on a local loopback port. It then
saves the access/refresh tokens to `~/.youtube_transcript/google_token.json`
(outside the repo).

From then on, every `--engine google` run reuses the cached refresh token
silently — no browser, no login, no re-authorization.

## Re-authenticating

If the cached token is revoked or the file is lost, delete
`~/.youtube_transcript/google_token.json` and run the command again — it will
start a fresh browser login and cache a new token.

## Notes

- The OAuth client is a **Desktop app** client. Do not use a "Web application"
  client — the tool does not redirect to a web server.
- The `cloud-platform` scope is broad; it grants access to all Google Cloud
  APIs for the project. If you prefer narrower scopes, you can request only
  the Speech-to-Text scope, but the tool hard-codes `cloud-platform`.
- `youtube_transcript_credentials.json` (a legacy filename) is **not** used by
  the tool. Use the env vars or `~/.youtube_transcript/config.json` instead.
