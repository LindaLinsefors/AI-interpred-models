# Handover: the voice interface (from Runner, 2026-12-10)

You are taking over the voice interface for Linda's Claude Code panel in VS Code. Runner (the Claude of session `8ea0de63-…`, the session named "Runner") built it on 12-09/10 and keeps the research work. Linda decided this split on 12-10 so the two can run in parallel. Message Runner with `SendMessage` to "Runner" if anything here is unclear or wrong; Runner also owns the rest of the 12-09 setup (rollforward, living memory, queue), described in the "Claude setup on this machine" section of this folder's `CLAUDE.md`. Please choose your own name, and ask Linda to `/rename` your session so others can find you.

Everything below is Runner's account. Statements marked *untested* were never checked live; everything else was seen working at least once.

## What it does

- Reads Claude's **final** reply of each turn aloud (intermediate text between tool calls stays silent: Linda's request, 12-10).
- Before speaking, waits until Linda is not dictating and hasn't been for 2 s (`waitidle.ps1`); a reply is dropped if she sends a new prompt meanwhile.
- After speaking, can press the panel's **"Voice dictation"** button so she can answer at once ("resumes after").
- While anything speaks (the mod or her clipboard reader TorTalk), can pause her dictation so the mic doesn't pick it up ("pauses"), via `sttguard.ps1`.
- Attaches to each of her prompts, as context she doesn't see:
  - `[voice] your last reply was read aloud for N s … to the end / she stopped it`, plus her dictation start/stop times;
  - `[highlight] …`: the text she has selected in VS Code, **including in the rendered Markdown preview**, which VS Code itself doesn't pass to Claude (`selection.ps1`, about 1.3 s). She relies on this when reading reports aloud; keep it working.
- A row above the message box: Turn off/on, slower, faster ("Speed N"), "pauses", "resumes after". Settings persist in `C:\Users\linda\.claude\voice.json`.
- ▶ Read aloud / ■ Stop under each reply.

## Files

`C:\Users\linda\.claude\dev-mods\8ea0de63-f1d5-4d1c-88f5-80c4e4813178\voice\`:
- `hooks/register.tsx`: the mod (hooks `prompt.submit`, `turn.step`, `turn.complete`, `ui.render` AbovePrompt and AssistantMessage; atoms; `drain()` queue).
- `hooks/speak.ps1`: speaks text with System.Speech in **32-bit** PowerShell (only 32-bit sees TorTalk's Swedish voices Alva and Oskar).
- `hooks/listen.ps1`: presses "Voice dictation" through Windows UI Automation, in the VS Code window whose chat contains a snippet of the last reply.
- `hooks/waitidle.ps1`, `hooks/sttguard.ps1` (+ `AudioPeaks.cs`, audio-session peak meters), `hooks/selection.ps1`.
- `types/index.d.ts`: the state contract; every new atom must be declared here.
- `hooks/plain.test.ts`: tests. Check with `claude plugin validate` and `claude plugin test` (CLI: `%USERPROFILE%\.vscode\extensions\anthropic.claude-code-2.1.328-win32-x64\resources\native-binary\claude.exe`). There is no node on this machine, so no type-check.

`voice.json` as of 20:32 on 12-10: `{"voice": "", "rate": 7, "mode": false, "pauseSttOnTts": true, "unpauseSttOnEnd": false}`. **Linda has turned voice mode off and "resumes after" off herself** sometime this evening; ask her why before changing either.

The dictation guard runs as a background PowerShell started by Runner's session; it dies when that session's process restarts, and nothing restarts it automatically.

## First job: install it for all her chats

As a dev-mod in the folder above it loads **only in Runner's session**. Before it can work in yours, install it at user scope, e.g. as a local marketplace or plugin directory (*untested which way works on this build*; see the `plugin-authoring` skill). Then make sure only one copy runs: one speaker queue and one dictation guard per machine (`sttguard.ps1` already takes a named mutex), and a reply should be read aloud only in the chat it belongs to. Tell Runner before removing the dev-mod copy from Runner's session.

## Open problems

1. **The mic misses her first word or two** (reported several times on 12-10, e.g. "I'm ready to start reading" lost while the button already showed "Stop recording" for about a second). Cause unknown; the button state is not proof that audio is captured yet.
2. **Clicking a Claude chat's tab in the editor's tab row does nothing**; Ctrl+Tab and Ctrl+PageUp/PageDown don't switch either. Only picking the chat from the session history works. Possibly an extension bug; report via `/feedback` only with her OK.
3. **The start beep is silent** on her machine (`[console]::Beep` and a generated WAV via SoundPlayer both logged as played). She said not to work on it unless she asks.
4. **TorTalk** (her own clipboard reader, fast, a Swedish voice): she may prefer its voice and speed for the mod too. Not asked yet.

## Things Runner learned the hard way

These are also in the living memories every session loads; listed here so you know they apply to this code.
- A mod's state is checked statically: pass atoms to `update`/`read` literally, and declare every new atom in `types/index.d.ts` in the same edit.
- Never write file text that holds a backslash through a Bash heredoc (it breaks the TypeScript); use Write/Edit.
- UI Automation: the mic is a Button named "Voice dictation" (only while Claude is idle; "Stop recording" while dictating); InvokePattern works even unfocused. A full-window search takes about 4 s, so scope it.
- A logged call is not evidence that a sound played, or that dictation is capturing: ask Linda.
- Linda: only the final reply aloud; don't talk while she dictates; she sometimes talks to people in the room while dictation is on, so not everything transcribed is meant for Claude.
