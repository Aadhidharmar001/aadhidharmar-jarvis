# JARVIS Mobile Access (Android PWA)

JARVIS uses a responsive Progressive Web App (PWA) for Android so you can chat, use voice input/output, monitor tasks, and approve Level 2 actions from your phone.

## Recommended Secure Remote Access: Tailscale

Never expose your local FastAPI backend directly to the public internet without authentication and HTTPS.

1. Set a strong `JARVIS_API_TOKEN` in `e:\javis\jarvis-ai\.env`.
2. Install **Tailscale** on your Windows PC and your Android phone (same Tailscale account).
3. Start JARVIS bound to your Tailscale IP (or `0.0.0.0` with `JARVIS_API_TOKEN` set).
4. On Android Chrome, open `http://<windows-tailscale-ip>:8000` (or Tailscale HTTPS Serve URL).
5. Open **Settings** in JARVIS and enter your `JARVIS_API_TOKEN`.
6. Tap Chrome menu -> **Add to Home screen** to install JARVIS as a standalone PWA.
