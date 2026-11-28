# To Do

## Text-to-speech

Add a local text-to-speech path alongside dictation, primarily "read the
selection aloud" (proofreading a dictation, listening to a long reply while
looking elsewhere).

Ideas taken from VoiceMode (`~/dev/voicemode`, `voice_mode/mouth/` and
`voice_mode/pronounce.py`):

- Kokoro as the local engine. VoiceMode runs it as an OpenAI-compatible
  `/v1/audio/speech` server, so a cloud TTS can stand in with the same call.
  Running it in-process (e.g. `kokoro-onnx`) avoids a second service, at the
  cost of the model staying resident in the daemon.
- A `speak` socket command plus a shortcut that reads the primary selection
  (`wl-paste --primary` / `xclip -o -selection primary`), and a second press
  that stops playback.
- Pronunciation rules for TTS in the same style as `replacements.txt`
  (VoiceMode uses `TTS pattern replacement` lines), e.g. reading "kas" or
  "RPMsg" correctly.
- Keep the mic closed while speaking, or ignore it, so dictation never
  transcribes the computer's own voice.
- Stream audio as it is synthesized so long text starts playing immediately;
  split on sentences.

Open questions: GPU vs. CPU for Kokoro next to `medium.en` (VRAM), and
whether TTS belongs in this daemon or a separate one.

## Spoken commands (maybe)

"scratch that", "new paragraph" and similar. If added, only fire when the
phrase ends the utterance and has at most a few words before it (VoiceMode's
`_matching_trailing_phrase`), so a long sentence that happens to end in a
trigger word is typed instead of being swallowed.
