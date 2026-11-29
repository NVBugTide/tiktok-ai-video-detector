# AI Video Detector – Frontend

This is the popup for the AI Video Detector Chrome extension. Open a TikTok video, click the extension icon, press **Scan Current Video**, and after a few seconds it tells you whether the video looks AI-generated. It's built with React, Vite and Tailwind CSS.

## What happens when you press Scan

First, the popup looks for the video that takes up most of your TikTok tab. That's the one you're watching, whether you're scrolling the feed or on a single video's page.

Then it needs the actual video to analyze. If the player points to a normal video file, the popup simply loads that file in your browser and sends it to the backend. Most of the time, though, TikTok streams videos in small pieces, so there's no single file to grab. In that case the popup briefly jumps to the start, middle and end of the video, records about two and a half seconds at each spot with the sound off, and then puts the video back exactly where you were. Those short clips are what get sent to the backend.

Finally, the backend scores the video and the popup shows the result: **Likely AI-Generated**, **Can't Tell for Sure** or **No Clear Signs of AI**, along with a score for each part of the video. Recent scans are saved, so they're still there the next time you open the popup.

A couple of things worth knowing:

- Keep the popup open until the scan is done. Closing it cancels the scan.
- The backend never downloads anything from TikTok on its own. Everything comes from the tab you already have open.

The details of the API live in `backend/README.md`.

## Running it locally

Install the dependencies once:

```bash
npm install
```

You can preview the layout with:

```bash
npm run dev
```

That's only good for checking how things look, though. Scanning relies on Chrome's extension APIs, so to try it for real you need to load it into Chrome.

## Loading it into Chrome

Build the extension:

```bash
npm run build
```

Then:

1. Go to `chrome://extensions` and turn on **Developer mode**.
2. Click **Load unpacked** and pick the `dist/` folder.
3. Start the backend from the repository root with `uvicorn backend.app.main:app --port 8000`.
4. Open any TikTok video and press **Scan Current Video**.

Whenever you change the code, run `npm run build` again and hit the reload button on the extension's card in `chrome://extensions`.

## Pointing it at a different backend

By default the popup talks to `http://localhost:8000`. If your backend lives somewhere else, create a file called `.env` in this folder:

```
VITE_API_BASE_URL=https://your-api.example.com
```

Chrome also needs permission to reach that address, so add `https://your-api.example.com/*` to `host_permissions` in `public/manifest.json`. Rebuild, reload the extension, and you're set.
