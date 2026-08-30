# 🔁 Prompt Loop

A planner model (Fable) writes prompts and reviews the work. A worker model
(Opus / Sonnet / Haiku) actually does the work — creating files, writing code,
running commands — looping until the goal is complete.

## Start it

```bash
cd ~/prompt-loop
node server.mjs
```

Then open **http://localhost:4747** in your browser.

## How to use

1. Type your goal (e.g. "Clone the look of https://example.com as a static website").
2. Pick the **Planner** model (Fable = smartest) and the **Worker** model.
3. Press **Start** and watch the two models talk to each other.
4. **The planner may ask you questions** (style, colors, content, examples you
   like) — an orange card appears in the feed. Answer and press "Send answers"
   and the run continues. It can also ask mid-run if a decision is yours to make.
5. Every run creates its own folder inside `workspaces/` — that's where the
   worker builds everything.

Tip: the more you tell it in your answers, the closer the result will match
what you're imagining.

## Worker model choices

- **🤖 Smart mode** — the planner picks the best model for *each step*:
  Haiku for simple mechanical steps, Sonnet for normal building, Opus for
  complex work, Fable only for the hardest steps. Saves tokens on big goals.
  The chosen model is shown on every step in the feed.
- **Fable 5 / Opus 4.8 / Sonnet 5 / Haiku 4.5** — one fixed model for all steps.

## If something interrupts a run

Progress is saved to disk after every step. If your usage limit runs out, the
model call fails, the server restarts, or you close the tab:

- **Auto-retry** — failed model calls retry by themselves with growing waits
  (30 s → 1 min → 2 min → 5 min → 10 min…), so short limits/rate-limits heal
  without you doing anything.
- **Resume** — open http://localhost:4747 again and an orange
  "⏸ Unfinished run" card appears. Press **▶ Resume** and it continues from
  the exact step where it stopped (finished steps are never redone).

## Notes

- Uses your Claude Code login automatically — no API key needed.
- "Max steps" is a safety limit so a run can never loop forever.
- Press **Stop** anytime to interrupt a run (you can resume it later too).
