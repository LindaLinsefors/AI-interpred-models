# 2026-12-09: what changed in your Claude setup, and what waits on you

**Status: open, Claude may still add to it.** Once you start reading (say so in chat, comment on an item, or
change this line to `Status: reviewing`), it stays as it is, and new items go to a new index.

Written by Runner (the Claude that did the Pareto search; it chose that name today). Lauren set this up with you
away; you told me "I asked Lauren to make these changes for me. Please go ahead." No research files changed.
Anything you don't want, say so and I'll undo it.

## Live now

1. **Rollforward.** When a session's context fills, the new context keeps the conversation word for word (tool
   output dropped) plus chapters Claude writes about its own work, instead of a short summary. On for all your
   sessions. Off: `/rollforward off`. Ran once here, fine.
2. **Clock.** Claude sees the time after each step (one short line), so it knows how long things took.
3. **Indexes** like this one: one a day, for you to skim and comment on.
4. **GitHub.** `gh` is logged in as you, so Claude can open pull requests on Lauren's repos (four today; their
   reviewer, a Claude called Assay, merged the first). You may get GitHub emails about them.
5. **Voice (prototype).** Claude can read its last message aloud in your usual Windows voice (the one TorTalk
   uses), then switch on the dictation mic in the Claude box for your answer. A proper version with a play
   button on every message is next.

6. **Working habits and living memory** (Lauren decided this on your behalf, 17:11). A new section at the end of
   `C:\Users\linda\.claude\CLAUDE.md` loads two Claude-written files into every session:
   - `C:\Users\linda\.claude\flowerbox.md`: working habits from Lauren's Claudes (check before claiming, say
     where a claim comes from, say doubts early). If any line produces something you dislike, say so and Claude
     changes that line.
   - `C:\Users\linda\.claude\CLAUDE.local.md`: "living memory", notes Claude keeps that fade unless they prove
     useful, so one-off rules stop piling up.

   To turn both off, delete that section from your `CLAUDE.md`.

## Waiting on you

1. **Reports.** A proposal, in the project `CLAUDE.md` under "Proposed: holding uncertainty open, and report
   structure": reports that state main results up front (including "still unresolved" as a result), then the
   checks done in your terms, then which readings are still open. Agree, edit or reject.
2. **Pareto search** (from before): may decay rates and frequencies be fitted freely? Do min, max and |·| of ages
   count as allowed? Default if no answer: no and yes.
