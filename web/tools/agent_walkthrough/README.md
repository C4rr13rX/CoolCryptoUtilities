# Agent Walkthrough Renderer

Creates local, desktop-first MP4 walkthroughs from real product screenshots,
local WAV narration, and JSON scene manifests. It does not call an image model,
generate UI art, contact a cloud TTS service, or publish/upload the result.

## Agent API

From `CoolCryptoUtilities/web`:

```powershell
python -m tools.agent_walkthrough.render path\to\scenes.json --validate
python -m tools.agent_walkthrough.render path\to\scenes.json --output path\to\review.mp4
```

Or call `validate_manifest(path)` and `render_walkthrough(path, output)` from
Python. The renderer returns JSON-compatible output paths, byte size, duration,
scene count, subtitle path, and timeline path. It also writes a still storyboard
under `frames/` beside the MP4.

Each scene has `image`, `title`, `kind`, optional `target: [x,y]` in source
image coordinates, optional `audio` (local PCM WAV), and `narration_text`.
Brand/product cards are supported for silent openings; narrated scenes should
use actual screenshots or captures of the resulting product output. Relative
asset paths resolve from the manifest folder. Audio duration controls scene
timing; the manifest's `seconds` can extend the display but never truncate
narration. Captions use short timed phrases and are also written as WebVTT.

Default output is YouTube-friendly 1920x1080 at 30 fps, with a 360 ms
crossfade in silent gaps between narrated scenes. A dark, restrained label
band and pointer callouts are drawn outside the screenshot; the screenshot
itself is never redrawn or altered. WAV mastering adapts C4rr13rX's local
renderer approach (voice EQ, high-frequency de-essing, gentle compression,
limiting) and is time-preserving. `--no-master-voice` disables it.

## Input contract

```json
{
  "app": "billing-pack",
  "product": "Billing Pack for Jira",
  "scenes": [
    {"kind":"brand", "image":"brand.png", "title":"AdamEdsall.com", "seconds":3},
    {"kind":"product", "image":"app-icon.png", "title":"Billing Pack for Jira", "seconds":3},
    {"kind":"screenshot", "image":"screens/period-and-basis.png",
     "title":"Set the billing period", "audio":"audio/period.wav",
     "narration_text":"Choose a period and review the billable issue types."}
  ]
}
```

## Boundaries

- The CLI/Python API is intentionally local; it does not expose an unauthenticated
  network render endpoint or accept arbitrary remote URLs.
- Replaceable narration remains separate WAV files. When regenerating a human
  voiceover, update the scene WAV and rerender; the text supplies the matching
  caption track.
- A valid MP4 and caption file do not verify a Marketplace submission or a
  published AdamEdsall.com tutorial. Those are separate release steps.
