# WorldForge Frontend

React + Vite frontend for the WorldForge AI world/video generation project.

## Requirements
- Node.js 18+
- npm
- Backend API (optional while building the UI)

## Run locally
```bash
npm install
cp .env.example .env
npm run dev
```
Open the local URL printed by Vite (normally http://localhost:5173).

## Build
```bash
npm run build
```

## Backend integration
The UI is intentionally separated from backend logic. Configure `VITE_API_BASE_URL` in `.env`.
The API adapter lives in `src/services/api.js`. Adjust endpoint paths and request/response mapping there to match the backend contract. Do not scatter fetch calls across UI components.

### Expected endpoint contract (suggested; backend team can change it)
| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/generation` | Start a generation job. Multipart form: `prompt`, `mode`, `action`, `style`, `files[]` |
| GET | `/generation/:jobId` | Get `status`, `progress`, `videoUrl`, `error` |
| GET | `/history` | List previous generations |
| POST | `/upload` | Optional standalone media upload |

Suggested start response:
```json
{ "jobId": "job_123", "status": "queued", "progress": 0 }
```
Suggested status response:
```json
{
  "jobId": "job_123",
  "status": "processing",
  "progress": 42,
  "videoUrl": null,
  "fps": 24,
  "latencyMs": 180
}
```
Completed response:
```json
{
  "jobId": "job_123",
  "status": "completed",
  "progress": 100,
  "videoUrl": "https://your-server/generated/video.mp4",
  "fps": 30,
  "latencyMs": 95
}
```

The frontend polls `/generation/:jobId` every 2.5 seconds. If the backend uses WebSockets or Server-Sent Events instead, replace the polling logic in `src/App.jsx`.

## Workspace pages
- **Explore** and **History** use the `/history` response; while the backend is unavailable, the UI keeps its sample creations visible and reports the history connection problem on the History page.
- **Favorites** and **Settings** are saved in this browser's local storage and are not synced between devices. Settings control the default generation mode, visual style, action, and keyboard movement.
- The header search filters creations in Explore, History, and Favorites. Press Enter in the search field to open Explore with the matching results.

## WebRTC integration
`src/services/webrtc.js` contains a small client helper:
- requests camera/microphone permission only after the user clicks Connect;
- attaches local media to a video element;
- creates an `RTCPeerConnection`;
- accepts ICE servers and signaling URL through configuration.

A working WebRTC session requires a backend signaling service (offer/answer exchange and ICE candidate relay) and, depending on network conditions, STUN/TURN configuration. The UI clearly shows whether the connection is actually connected; it does not fake a live connection.

## WASD controls
W/A/S/D are captured only while the WorldForge page is active and focus is not inside an input, textarea, select, or editable element. The current control state is displayed on screen. When WebRTC signaling is connected, the frontend sends `{ "type": "controls", "keys": ["W", "A"] }` over the signaling WebSocket. The backend team should implement this message type and map the keys to world movement commands.

## Important
- FPS and latency are shown as `—` until real values arrive from the backend or WebRTC stats.
- Video generation requires a compatible video model/service on the backend. An LLM alone does not generate the final video.
- This frontend does not contain API keys. Keep secrets on the backend.
