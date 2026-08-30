// Prompt Loop — a planner model writes prompts & reviews, a worker model does the work.
// The planner can ask YOU questions whenever it needs more detail to match your vision.
// Progress is saved after every step: failed calls auto-retry, and interrupted runs
// can be resumed from where they stopped.
// Run with:  node server.mjs   then open http://localhost:4747
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { query } from '@anthropic-ai/claude-agent-sdk';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = 4747;
const WORKSPACES = path.join(__dirname, 'workspaces');
const runs = new Map(); // runId -> run (for answering questions mid-run)

const WORKER_MODELS = {
  'claude-haiku-4-5': 'Haiku 4.5',
  'claude-sonnet-5': 'Sonnet 5',
  'claude-opus-4-8': 'Opus 4.8',
  'claude-fable-5': 'Fable 5',
};

// In smart mode the planner names the worker model for each instruction.
function smartRules(run) {
  if (run.worker !== 'smart') return '';
  return `
SMART MODE: you also choose which worker model runs each instruction, to balance quality against cost.
Available worker models, cheapest first:
- "claude-haiku-4-5" — fast & cheap; simple mechanical steps (copy files, small text files, run a command, simple checks)
- "claude-sonnet-5" — strong all-rounder; most coding and building work
- "claude-opus-4-8" — complex work; tricky code, multi-file builds, careful debugging
- "claude-fable-5" — the most capable and most expensive; only the hardest reasoning, architecture or design-critical steps
Pick the CHEAPEST model that will still do the step really well, and include it in your JSON as:
"worker_model": "<one of the ids above>"
`;
}

function chooseWorker(run, resp) {
  if (run.worker !== 'smart') return run.worker;
  return WORKER_MODELS[resp.worker_model] ? resp.worker_model : 'claude-sonnet-5';
}

// ---------- persistence (survive limits, crashes, closed tabs) ----------

function statePath(run) { return path.join(run.workspace, 'state.json'); }

function saveState(run, cur) {
  const state = {
    status: cur.status, // 'running' | 'done' | 'maxsteps'
    goal: run.goal,
    planner: run.planner,
    worker: run.worker,
    maxSteps: run.maxSteps,
    plan: run.plan,
    qa: run.qa,
    history: run.history.map(h => ({ ...h, report: String(h.report).slice(0, 2500) })),
    step: cur.step,
    instruction: cur.instruction,
    workerModel: cur.workerModel,
    updated: new Date().toISOString(),
  };
  try { fs.writeFileSync(statePath(run), JSON.stringify(state, null, 2)); } catch {}
}

function listUnfinished() {
  let dirs = [];
  try { dirs = fs.readdirSync(WORKSPACES); } catch { return []; }
  const active = new Set([...runs.values()].map(r => r.workspace));
  const out = [];
  for (const dir of dirs) {
    try {
      const st = JSON.parse(fs.readFileSync(path.join(WORKSPACES, dir, 'state.json'), 'utf8'));
      if (st.status === 'running' && !active.has(path.join(WORKSPACES, dir))) {
        out.push({ dir, goal: st.goal, step: st.step, planner: st.planner, worker: st.worker, updated: st.updated });
      }
    } catch {}
  }
  return out.sort((a, b) => (b.updated || '').localeCompare(a.updated || '')).slice(0, 5);
}

// ---------- retry (limits / rate limits / glitches) ----------

const RETRY_WAITS = [30, 60, 120, 300, 600, 600, 600]; // seconds

const sleep = ms => new Promise(r => setTimeout(r, ms));

// A model's usage cap has been hit (won't clear on a short retry) — the user
// should switch models to continue. Distinct from a transient rate-limit/overload,
// which we only escalate to a model switch after a couple of failed retries.
function classifyModelError(e) {
  const m = String(e && e.message || '').toLowerCase();
  // Covers the real Claude Code wording: "You've reached your Fable 5 limit.
  // Run /usage-credits to continue or switch models with /model."
  const hard = /usage limit|usage cap|usage-credits|reached your|switch models|quota|credit balance|insufficient|plan limit|limit reached|limit exceeded|exceeded your|out of tokens/.test(m);
  const soft = /rate limit|rate_limit|\b429\b|too many requests|overloaded|\b529\b/.test(m);
  return { hard, soft };
}

// Pause the run and let the human pick a different model to continue with.
// Resolves to a model id, or '__wait__' if they'd rather keep waiting on the same one.
function askUserForModel(run, send, { role, failedModel, error }) {
  const options = Object.entries(WORKER_MODELS)
    .filter(([id]) => id !== failedModel)
    .map(([id, name]) => ({ id, name }));
  send({
    type: 'switch',
    runId: run.id,
    role,
    failedModel,
    failedName: WORKER_MODELS[failedModel] || failedModel,
    error,
    options,
  });
  send({ type: 'status', text: `${role === 'planner' ? 'Planner' : 'Worker'} model limit reached — pick another model below to continue…` });
  return new Promise((resolve, reject) => {
    run.pending = { resolve, reject };
  });
}

// opts.modelRef = { model } (mutable): on a limit error, offer a model switch and,
// if the user picks one, update modelRef.model so the next attempt uses it.
async function withRetry(run, send, label, fn, opts = {}) {
  for (let attempt = 0; ; attempt++) {
    try {
      return await fn();
    } catch (e) {
      if (run.aborted || e.message === 'aborted') throw e;

      if (opts.modelRef) {
        const { hard, soft } = classifyModelError(e);
        if (hard || (soft && attempt >= 1)) {
          const picked = await askUserForModel(run, send, {
            role: opts.role,
            failedModel: opts.modelRef.model,
            error: e.message,
          });
          if (run.aborted) throw new Error('aborted');
          if (picked && picked !== '__wait__' && picked !== opts.modelRef.model) {
            opts.modelRef.model = picked;
            send({ type: 'tool', text: `🔀 Switched ${opts.role} model to ${WORKER_MODELS[picked] || picked} — continuing where it stopped.` });
            attempt = -1; // reset the backoff now that we're on a fresh model
            continue;
          }
          // user chose to keep waiting — fall through into the timed retry
        }
      }

      if (attempt >= RETRY_WAITS.length) {
        throw new Error(`${label} kept failing (${e.message}). Your progress is saved — press Resume on the main page to continue later.`);
      }
      const wait = RETRY_WAITS[attempt];
      const pretty = wait >= 60 ? `${Math.round(wait / 60)} min` : `${wait} s`;
      send({ type: 'tool', text: `⏳ ${label} hit a problem (${e.message}) — retrying in ${pretty} (attempt ${attempt + 1}/${RETRY_WAITS.length}). Progress is saved, you can also close this and Resume later.` });
      send({ type: 'status', text: `Waiting ${pretty} before retrying…` });
      for (let i = 0; i < wait; i++) {
        if (run.aborted) throw new Error('aborted');
        await sleep(1000);
      }
      send({ type: 'status', text: `Retrying ${label.toLowerCase()}…` });
    }
  }
}

// ---------- helpers ----------

function extractJson(text) {
  const start = text.indexOf('{');
  const end = text.lastIndexOf('}');
  if (start === -1 || end === -1 || end <= start) throw new Error('No JSON found in planner reply');
  return JSON.parse(text.slice(start, end + 1));
}

function toolSummary(block) {
  const i = block.input || {};
  switch (block.name) {
    case 'Bash':      return `Running command: ${String(i.command || '').slice(0, 120)}`;
    case 'Write':     return `Creating file: ${i.file_path || ''}`;
    case 'Edit':      return `Editing file: ${i.file_path || ''}`;
    case 'Read':      return `Reading file: ${i.file_path || ''}`;
    case 'Glob':
    case 'Grep':      return `Searching files: ${i.pattern || ''}`;
    case 'WebFetch':  return `Fetching web page: ${i.url || ''}`;
    case 'WebSearch': return `Searching the web: ${i.query || ''}`;
    default:          return `Using tool: ${block.name}`;
  }
}

// Run one Agent SDK query, streaming tool uses to the UI. Returns final text.
async function runAgent({ prompt, options, run, onTool }) {
  const q = query({ prompt, options });
  run.active = q;
  let finalText = '';
  try {
    for await (const message of q) {
      if (run.aborted) break;
      if (message.type === 'assistant' && message.message?.content) {
        for (const block of message.message.content) {
          if (block.type === 'tool_use' && onTool) onTool(toolSummary(block));
        }
      }
      if (message.type === 'result') {
        if (message.subtype !== 'success') {
          throw new Error(`Agent ended early (${message.subtype})`);
        }
        finalText = message.result || '';
      }
    }
  } finally {
    run.active = null;
  }
  if (run.aborted) throw new Error('aborted');
  return finalText;
}

// Pause the run and wait for the human to answer questions in the browser.
function askUser(run, send, questions) {
  send({ type: 'ask', runId: run.id, questions });
  send({ type: 'status', text: 'Waiting for your answers below…' });
  return new Promise((resolve, reject) => {
    run.pending = { resolve, reject };
  });
}

// ---------- planner ----------

const PLANNER_SYSTEM = `You are the PLANNER in a two-model loop. You never do any work yourself — you have no tools.
A separate WORKER agent (with file, bash, and web tools) executes the instructions you write, inside a workspace folder.

Your #1 priority: the final result must match what the USER is imagining, not just technically satisfy the words of the goal.
Users carry a mental picture (style, mood, colors, content, level of polish) that they rarely write down. Whenever important
choices are left to imagination — especially for anything visual, creative, or open-ended — ASK THE USER before building.
Ask short, simple questions a non-technical person can answer (offer example options they can pick from). Never ask about
things you can decide yourself or that don't change the outcome.

Your job each cycle: break the goal into small verifiable steps, write one clear self-contained instruction at a time,
review the worker's report after each step, demand fixes when something is wrong or below the user's expectations, ask the
user when only they can decide, and declare completion only when the goal is truly met to a quality the user would love.
Instructions must be complete on their own — the worker does not see your plan, earlier steps, or the user's answers,
only the instruction text you write, so bake every user preference into each instruction.
Always respond with ONLY a JSON object, no other text.`;

async function askPlanner(run, send, userPrompt) {
  const modelRef = { model: run.planner };
  const result = await withRetry(run, send, 'The planner', async () => {
    const text = await runAgent({
      prompt: userPrompt,
      options: {
        model: modelRef.model,
        systemPrompt: PLANNER_SYSTEM,
        tools: [],
        maxTurns: 1,
        cwd: run.workspace,
      },
      run,
    });
    return extractJson(text);
  }, { role: 'planner', modelRef });
  run.planner = modelRef.model; // keep any switch for the rest of the run
  return result;
}

function qaBlock(run) {
  if (run.qa.length === 0) return '';
  return `\nThe user has answered your questions:\n` +
    run.qa.map(({ q, a }) => `Q: ${q}\nA: ${a}`).join('\n') + '\n';
}

function historyBlock(run) {
  if (run.history.length === 0) return '(no steps done yet)';
  return run.history
    .map(h => `--- Step ${h.step} ---\nInstruction given: ${h.instruction}\nWorker report: ${String(h.report).slice(0, 2500)}\nYour verdict: ${h.verdict} — ${h.feedback}`)
    .join('\n');
}

// ---------- the loop ----------

async function runLoop(run, send) {
  fs.mkdirSync(run.workspace, { recursive: true });
  let instruction, workerModel, step;

  if (run.resume) {
    ({ instruction, workerModel, step } = run.resume);
    const workerLabel = run.worker === 'smart'
      ? `Smart mode (this step: ${WORKER_MODELS[workerModel] || workerModel})`
      : (WORKER_MODELS[run.worker] || run.worker);
    send({ type: 'planner', phase: 'RESUMED', text: `Continuing where the run stopped — step ${step}.\nPlanner: ${WORKER_MODELS[run.planner] || run.planner} · Worker: ${workerLabel}\nGoal: ${run.goal}` });
    if (run.plan.length) send({ type: 'planner', phase: 'PLAN', text: run.plan.map((s, i) => `${i + 1}. ${s}`).join('\n') });
  } else {
    send({ type: 'status', text: 'Planner is analyzing your goal…' });

    // 1. Planner clarifies the goal with the user (up to 3 rounds), then makes the plan.
    let first;
    for (let round = 0; ; round++) {
      const noMore = round >= 3;
      first = await askPlanner(run, send, `GOAL: ${run.goal}

The worker's workspace folder is: ${run.workspace}
All files must be created inside that folder.
${smartRules(run)}${qaBlock(run)}
First decide whether you need more information from the user so the result matches what they are imagining
(style, look and feel, colors, content, examples they like, scope, who it is for).
${noMore
  ? 'You have already asked enough questions — you MUST now produce the plan and make sensible choices for anything still unknown.'
  : `If yes, respond with JSON: {"questions": ["question 1", "question 2", ...]} — at most 5 short questions,
each easy for a non-technical person to answer (suggest example options inside the question where helpful).
If you already have enough information, respond with JSON:`}
{"plan": ["short description of step 1", "step 2", ...],
 "instruction": "the full, self-contained instruction for the worker to perform step 1 (include every user preference)"${run.worker === 'smart' ? ',\n "worker_model": "model id for step 1 (see SMART MODE rules)"' : ''}}`);

      if (!noMore && Array.isArray(first.questions) && first.questions.length > 0) {
        const answers = await askUser(run, send, first.questions.slice(0, 5));
        first.questions.slice(0, 5).forEach((q, i) => run.qa.push({ q, a: answers[i] || '(no answer)' }));
        send({ type: 'status', text: 'Planner is updating the plan with your answers…' });
        continue;
      }
      break;
    }

    run.plan = first.plan || [];
    send({ type: 'planner', phase: 'PLAN', text: run.plan.map((s, i) => `${i + 1}. ${s}`).join('\n') });
    instruction = first.instruction;
    workerModel = chooseWorker(run, first);
    step = 1;
  }

  saveState(run, { status: 'running', instruction, workerModel, step });

  while (step <= run.maxSteps) {
    if (run.aborted) throw new Error('aborted');
    const modelTag = run.worker === 'smart' ? ` — worker: ${WORKER_MODELS[workerModel]}` : '';
    send({ type: 'step', text: `Step ${step} of max ${run.maxSteps}${modelTag}` });
    send({ type: 'planner', phase: `INSTRUCTION FOR WORKER (step ${step}${modelTag})`, text: instruction });
    send({ type: 'status', text: `Worker (${WORKER_MODELS[workerModel] || workerModel}) is executing step ${step}…` });

    // 2. Worker executes the instruction
    const workerInstruction = instruction;
    const workerRef = { model: workerModel };
    const report = await withRetry(run, send, 'The worker', () => runAgent({
      prompt: `${workerInstruction}

When you are done, end with a clear report of exactly what you did, which files you created or changed, and anything that failed.`,
      options: {
        model: workerRef.model,
        cwd: run.workspace,
        permissionMode: 'acceptEdits',
        allowedTools: ['Read', 'Write', 'Edit', 'Bash', 'Glob', 'Grep', 'WebFetch', 'WebSearch'],
        maxTurns: 60,
        systemPrompt: `You are the WORKER agent. Work only inside ${run.workspace}. Follow the instruction exactly and report honestly — if something failed, say so.`,
      },
      run,
      onTool: t => send({ type: 'tool', text: t }),
    }), { role: 'worker', modelRef: workerRef });
    if (workerRef.model !== workerModel) {
      workerModel = workerRef.model;
      // In fixed-worker mode, apply the switch to the whole run so later steps
      // don't keep hitting the same exhausted model. In smart mode the planner
      // picks per step, so leave its choice alone.
      if (run.worker !== 'smart') run.worker = workerModel;
    }
    send({ type: 'worker', text: report });

    // 3. Planner reviews
    send({ type: 'status', text: `Planner is reviewing step ${step}…` });
    const review = await askPlanner(run, send, `GOAL: ${run.goal}
Workspace: ${run.workspace}
Overall plan: ${JSON.stringify(run.plan)}
${smartRules(run)}${qaBlock(run)}
History of completed steps:
${historyBlock(run)}

--- Current step ${step} ---
Instruction you gave: ${instruction}
Worker's report: ${report.slice(0, 6000)}

Review the worker's report against the goal AND the user's stated preferences. Respond with JSON:
{"verdict": "fix" | "next" | "ask" | "complete",
 "feedback": "what was good/wrong, one or two sentences",
 "questions": ["..."] (ONLY when verdict is ask — questions only the human user can answer, max 3),
 "instruction": "if fix: full corrected instruction to redo/repair this step; if next: full self-contained instruction for the following step; if ask or complete: empty string"${run.worker === 'smart' ? ',\n "worker_model": "model id for that instruction (see SMART MODE rules; required when verdict is fix or next)"' : ''}}`);

    run.history.push({ step, instruction, report, verdict: review.verdict, feedback: review.feedback || '' });
    send({ type: 'planner', phase: `REVIEW (step ${step}) — ${String(review.verdict).toUpperCase()}`, text: review.feedback || '' });

    if (review.verdict === 'complete') {
      saveState(run, { status: 'done', instruction: '', workerModel, step });
      send({ type: 'done', text: `The planner confirmed your goal is complete after ${step} step(s).\nEverything was built in:\n${run.workspace}` });
      return;
    }

    if (review.verdict === 'ask' && Array.isArray(review.questions) && review.questions.length > 0) {
      const answers = await askUser(run, send, review.questions.slice(0, 3));
      review.questions.slice(0, 3).forEach((q, i) => run.qa.push({ q, a: answers[i] || '(no answer)' }));
      send({ type: 'status', text: 'Planner is planning the next step with your answers…' });
      const followup = await askPlanner(run, send, `GOAL: ${run.goal}
Workspace: ${run.workspace}
Overall plan: ${JSON.stringify(run.plan)}
${smartRules(run)}${qaBlock(run)}
History of completed steps:
${historyBlock(run)}

The user just answered your questions (see the answers above). Using those answers, write the next instruction.
Respond with JSON:
{"feedback": "one sentence on how you'll apply the user's answers",
 "instruction": "full self-contained instruction for the worker's next step (include every user preference)"${run.worker === 'smart' ? ',\n "worker_model": "model id for that instruction (see SMART MODE rules)"' : ''}}`);
      send({ type: 'planner', phase: 'UPDATED DIRECTION', text: followup.feedback || '' });
      instruction = followup.instruction;
      workerModel = chooseWorker(run, followup);
    } else {
      instruction = review.instruction;
      workerModel = chooseWorker(run, review);
    }

    if (!instruction) throw new Error('Planner returned no next instruction');
    step += 1;
    saveState(run, { status: 'running', instruction, workerModel, step });
  }
  saveState(run, { status: 'maxsteps', instruction: '', workerModel, step });
  send({ type: 'stopped', text: `Reached the maximum of ${run.maxSteps} steps. Work so far is in ${run.workspace} — start again with a higher limit or a narrower goal to continue.` });
}

// ---------- http server ----------

async function readBody(req) {
  let body = '';
  for await (const chunk of req) body += chunk;
  return JSON.parse(body);
}

const server = http.createServer(async (req, res) => {
  if (req.method === 'GET' && (req.url === '/' || req.url === '/index.html')) {
    res.writeHead(200, { 'Content-Type': 'text/html' });
    res.end(fs.readFileSync(path.join(__dirname, 'public', 'index.html')));
    return;
  }

  // Unfinished runs that can be resumed.
  if (req.method === 'GET' && req.url === '/api/runs') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify(listUnfinished()));
    return;
  }

  // The browser posts the user's answers here while a run is paused on a question.
  if (req.method === 'POST' && req.url === '/api/answer') {
    let params;
    try { params = await readBody(req); } catch { res.writeHead(400).end(); return; }
    const run = runs.get(params.runId);
    if (run && run.pending) {
      const { resolve } = run.pending;
      run.pending = null;
      resolve(Array.isArray(params.answers) ? params.answers : []);
      res.writeHead(200, { 'Content-Type': 'application/json' }).end('{"ok":true}');
    } else {
      res.writeHead(404).end('No question waiting');
    }
    return;
  }

  // The browser posts the chosen model here when a run is paused on a limit.
  if (req.method === 'POST' && req.url === '/api/switch') {
    let params;
    try { params = await readBody(req); } catch { res.writeHead(400).end(); return; }
    const run = runs.get(params.runId);
    if (run && run.pending) {
      const { resolve } = run.pending;
      run.pending = null;
      resolve(params.model || '__wait__');
      res.writeHead(200, { 'Content-Type': 'application/json' }).end('{"ok":true}');
    } else {
      res.writeHead(404).end('No switch waiting');
    }
    return;
  }

  if (req.method === 'POST' && req.url === '/api/run') {
    let params;
    try { params = await readBody(req); } catch { res.writeHead(400).end(); return; }

    res.writeHead(200, { 'Content-Type': 'application/x-ndjson', 'Cache-Control': 'no-cache' });
    const send = ev => { try { res.write(JSON.stringify(ev) + '\n'); } catch {} };

    let run;
    if (params.resumeDir) {
      // Resume an interrupted run from its saved state — optionally on new models.
      try {
        const dir = path.basename(params.resumeDir);
        const st = JSON.parse(fs.readFileSync(path.join(WORKSPACES, dir, 'state.json'), 'utf8'));
        const planner = WORKER_MODELS[params.planner] ? params.planner : st.planner;
        const worker = (params.worker === 'smart' || WORKER_MODELS[params.worker]) ? params.worker : st.worker;
        // Next step's worker model: a fixed worker choice takes effect immediately;
        // smart mode keeps the planner's saved per-step pick.
        const workerModel = worker === 'smart'
          ? (st.workerModel || 'claude-sonnet-5')
          : worker;
        run = {
          id: crypto.randomUUID(),
          goal: st.goal,
          planner,
          worker,
          maxSteps: st.maxSteps,
          workspace: path.join(WORKSPACES, dir),
          plan: st.plan || [],
          history: st.history || [],
          qa: st.qa || [],
          resume: {
            instruction: st.instruction,
            workerModel,
            step: st.step || 1,
          },
          aborted: false, active: null, pending: null,
        };
        if (!run.resume.instruction) throw new Error('This run has no saved next step');
      } catch (e) {
        send({ type: 'error', text: `Could not resume: ${e.message}` });
        res.end();
        return;
      }
    } else {
      const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      run = {
        id: crypto.randomUUID(),
        goal: params.goal,
        planner: params.planner || 'claude-fable-5',
        worker: params.worker || 'claude-opus-4-8',
        maxSteps: Math.min(params.maxSteps || 10, 30),
        workspace: path.join(WORKSPACES, `run-${stamp}`),
        plan: [],
        history: [],
        qa: [],
        aborted: false, active: null, pending: null,
      };
    }
    runs.set(run.id, run);

    // res 'close' fires when the browser disconnects (Stop button, closed tab,
    // network drop). req 'close' does NOT work here — it fires when the request
    // body finishes, which has already happened by this point.
    res.on('close', () => {
      if (res.writableEnded) return; // normal completion, not a disconnect
      run.aborted = true;
      if (run.active) run.active.interrupt().catch(() => {});
      if (run.pending) { run.pending.reject(new Error('aborted')); run.pending = null; }
    });

    try {
      await runLoop(run, send);
    } catch (e) {
      if (!run.aborted) send({ type: 'error', text: e.message });
    } finally {
      runs.delete(run.id);
    }
    res.end();
    return;
  }

  res.writeHead(404).end('Not found');
});

server.listen(PORT, () => {
  console.log(`🔁 Prompt Loop running — open http://localhost:${PORT}`);
  console.log(`   Workspaces will be created in ${WORKSPACES}`);
});
