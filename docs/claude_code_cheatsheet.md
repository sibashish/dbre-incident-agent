# Claude Code Cheatsheet

A working reference for Claude Code, with examples from this repo. Claude Code changes often: type `/help` in a session for the commands your version has, and see the official docs at https://code.claude.com/docs.

---

## 1. Context Files & Setup

### The CLAUDE.md hierarchy

Claude Code loads memory files at the start of every session, from broadest to most specific. More specific files win when instructions conflict.

| File | Scope | Typical content |
| :--- | :--- | :--- |
| `~/.claude/CLAUDE.md` | You, in every repo | Personal preferences: "Use `.venv` for Python", "Keep functions small", "Never commit secrets" |
| `./CLAUDE.md` | The project; committed to git for the whole team | Commands, architecture, conventions. Generate a first draft with `/init` |
| `./CLAUDE.local.md` | The project, only on your machine | Local Docker ports, your AWS profile name. Add it to `.gitignore` yourself if it isn't already ignored |
| `<subfolder>/CLAUDE.md` | That part of the repo | Loaded when Claude works with files in that folder (e.g. `terraform/CLAUDE.md`) |
| `.claude/rules/*.md` | Topic rules | One file per topic (`terraform.md`, `testing.md`). Optional YAML frontmatter `paths: ["terraform/**"]` loads a rule only when Claude touches matching files |

Other useful files:

- **Imports:** a CLAUDE.md can pull in another file with `@path/to/file.md`, e.g. `@docs/llm-evals-guide.md`. Use this sparingly, because imported files count against context too.
- **Settings and permissions:** `~/.claude/settings.json` (user), `.claude/settings.json` (project, committed), `.claude/settings.local.json` (project, your machine only). Permission allow/deny rules, environment variables and hooks live here. Edit them with `/permissions`, `/config` or `/hooks` rather than by hand.
- **Skills and custom commands:** reusable prompts as Markdown files. A skill is `.claude/skills/<name>/SKILL.md`; an older-style command is `.claude/commands/<name>.md`. Both are invoked as `/<name>` (project ones show "(project)" in the menu). Use `~/.claude/...` instead of `.claude/...` to make them available in every repo.
- **Subagents:** `.claude/agents/<name>.md` defines a specialist agent (its own prompt, tools and model). Manage them with `/agents`.

### What to put in CLAUDE.md

Keep it short (well under ~200 lines). Include only what Claude can't work out by reading the code, because everything in it is loaded into every session:

- **Exact commands:** how to set up, run, test and lint. For this repo: `source .venv/bin/activate`, `docker compose up -d postgres-pgvector`, `RUN_EVALS=1 pytest -s`.
- **Architecture that spans files:** e.g. the vector-backend dispatchers and the `call_llm` provider switch, and the hit schema every backend must return.
- **Conventions:** Pydantic models for structured LLM output, logging to `gemini_telemetry.log` instead of stdout, how errors are handled.
- **Hard rules ("never"):** "Never run `terraform apply` or `destroy` without confirmation", "Never drop non-sample tables", "Never print or commit API keys", "Commit and push only when asked".
- **Cost and safety reminders:** "Stop Aurora after testing: `aws rds stop-db-cluster --db-cluster-identifier fde-pgvector-dev`".

What to leave out: anything obvious from the code, generic advice ("write clean code"), long tutorials (link to a doc instead), and anything that changes weekly.

---

## 2. Core Commands & Shortcuts

| Command / key | What it does |
| :--- | :--- |
| `/init` | Scans the repo and writes a starting `CLAUDE.md` (or suggests improvements to an existing one) |
| `/clear` | Starts a fresh conversation. Use it between unrelated tasks |
| `/compact [focus]` | Summarizes the conversation so far to free up context, keeping what you name, e.g. `/compact keep the Aurora TLS fix and eval numbers` |
| `/context` | Shows what is using the context window (files, memory, conversation) |
| `/btw <question>` | Asks a quick side question without adding it to the main conversation |
| `/model` | Switches model mid-session, e.g. a stronger model for planning and a faster one for routine edits |
| `/memory` | Opens your loaded CLAUDE.md files for editing |
| `/permissions` | Views and edits which tools and commands run without asking |
| `/resume` | Picks up an earlier conversation. From the shell: `claude --continue` (latest) or `claude --resume` (choose one) |
| `/rewind` | Restores code and/or conversation to an earlier checkpoint |
| `/agents`, `/hooks`, `/mcp` | Manage subagents, hooks and MCP servers |
| `/config`, `/status`, `/doctor` | Settings, current account/model/version, and an installation health check |
| `@file` / `@folder` | Puts specific files into your prompt: `@helper/llm.py why is the timeout 30s?` |
| `! <command>` | Runs a shell command directly and adds its output to the conversation: `! git status`. Also the way to run interactive logins Claude can't do itself, e.g. `! aws login` |
| `Shift + Tab` | Cycles permission modes: default (asks before edits) → accept edits → plan mode (read-only). Some setups also offer an auto mode in this cycle |
| `Esc` | Stops Claude mid-response; your conversation is kept |
| `Esc Esc` | Opens the rewind menu to go back to an earlier message and checkpoint |
| `Ctrl + B` | Moves a running shell command (a long test run, a Docker build) to the background so you can keep working |
| `Ctrl + C` | Cancels the current input or operation; press twice to exit |

From the shell:

```bash
claude                          # start an interactive session in the current folder
claude "explain evals/"         # start with a first prompt
claude -p "summarize git log -5" # headless: print the answer and exit (good for scripts and CI)
claude --continue               # resume the most recent conversation
claude --model <model>          # pick the model at startup
```

---

## 3. Techniques AI Engineers Use Most

- **Plan before you build.** For multi-file changes, switch to plan mode (`Shift + Tab` until it shows plan mode). Claude reads code and proposes a plan without editing anything. Review the plan, then let it implement.
- **Give a verification target.** Tell Claude how it will know it's done: "Make the change, then run `RUN_EVALS=1 LLM_PROVIDER=claude pytest -s` and iterate until all 6 tests pass and the baseline comparison shows no regressed cases."
- **Ask for evidence, not just a summary.** "Show me the failing test output", "Which model answered these calls? Check `gemini_telemetry.log`". This catches confident-but-wrong answers early.
- **Use subagents for heavy reading.** "Use a subagent to find every place that calls `call_gemini` directly." The subagent does the file reading in its own context and returns only the answer, which keeps your main conversation small.
- **Keep sessions focused.** `/clear` between unrelated tasks. For long tasks, `/compact` with a focus when the conversation gets long, rather than starting over.
- **Write durable lessons into CLAUDE.md.** When you correct Claude twice about the same thing (e.g. stale AWS environment variables), add one line to CLAUDE.md so the next session knows.
- **Review before committing.** Ask for the diff (`! git diff`), or run `/code-review` if your version has it, before you approve a commit or push.

---

## 4. Working in Parallel

- **Git worktrees.** Each worktree is a separate checkout of the repo on its own branch, so two Claude sessions can edit at the same time without touching each other's files. Recent Claude Code versions can create one for you (`claude --worktree`); otherwise do it with git:

  ```bash
  git worktree add ../aiw-mcp -b feature/mcp-server
  cd ../aiw-mcp && claude
  ```

  Remember that each worktree needs its own `.venv` and `.env`.

- **Split terminal panes (iTerm2, tmux, VS Code terminals).** For example, pane A builds the planned MCP server in one worktree while pane B grows the golden eval set in another.
- **Background work.** `Ctrl + B` moves a running command to the background. You can also ask Claude to run long commands in the background, such as a 7-minute Gemini eval.
- **Avoid shared-resource collisions.** Parallel sessions still share Docker, Aurora, Pinecone and API quotas. Two eval runs at once against the same Gemini free-tier key will push more calls onto the fallback models.

---

## 5. MCP Servers & GitHub

### Connecting MCP servers (`claude mcp add`)

MCP servers give Claude extra tools: databases, docs, browsers, ticketing systems. Each server is added at a scope:

| Scope | Flag | Stored in | Who gets it |
| :--- | :--- | :--- | :--- |
| Local (default) | `--scope local` | Your user config, for this project only | You, in this repo |
| Project | `--scope project` | `.mcp.json` in the repo (commit it) | Everyone who clones the repo |
| User | `--scope user` | Your user config | You, in every repo |

```bash
# Local stdio server, e.g. the read-only Postgres diagnostics server planned for this repo
claude mcp add --transport stdio db-diag -- python3 mcp_servers/db_diagnostics_mcp.py

# Remote HTTP server, e.g. GitHub's hosted MCP server (authenticate when prompted)
claude mcp add --transport http github https://api.githubcopilot.com/mcp/

claude mcp list            # from the shell: list servers and their status
claude mcp remove db-diag  # remove one
/mcp                       # inside a session: status, authentication, tools
```

Security notes:

- Only add servers you trust. A server's tool output is input to Claude and can contain prompt-injection text.
- For database servers, enforce read-only in the database (a role with read-only privileges and `default_transaction_read_only = on`), not just in the server code.
- Keep secrets in environment variables, not in a committed `.mcp.json`.

### GitHub

- **Local `gh` CLI:** `brew install gh && gh auth login`. Claude then uses `gh` to create PRs, read issues, review PR diffs and inspect failed CI runs (`gh run view <run-id> --log-failed`).
- **Claude in GitHub (`/install-github-app`):** run it inside a session to install the Claude GitHub app and add a GitHub Actions workflow. You can then mention `@claude` in a PR or issue comment to get a review or a fix pushed to a branch. It needs an Anthropic API key (or cloud-provider credentials) as a repository secret, and it runs on your Actions minutes.

---

## 6. Permissions, Hooks & Safety

- **Permission modes:** default asks before edits and commands; accept-edits auto-approves file edits; plan mode is read-only. Avoid `--dangerously-skip-permissions` outside a disposable sandbox or container.
- **Allow rules for routine commands:** approve safe, frequent commands once (e.g. `Bash(git status)`, `Bash(pytest:*)`) through `/permissions` or `.claude/settings.json`. Keep anything destructive (`terraform destroy`, `aws rds delete-*`, `git push --force`) on ask.
- **Hooks:** shell commands Claude Code runs automatically on events, e.g. run `ruff format` after every file edit, or block edits to `.env`. Configure with `/hooks`. Hooks are enforced by the harness, so they're more reliable than a CLAUDE.md instruction.
- **Secrets:** keep keys in `.env` (gitignored). Don't paste keys into the chat; if one appears in a transcript, rotate it.

---

## 7. Lessons From This Repo

- **Stale cloud credentials.** A session inherits the environment variables from when it started. After `awsrefresh` in another terminal, the session still has the old values, so run the login inside the session (`! aws login`) or restart it.
- **Subscription vs API billing.** A Claude Pro/Max plan covers Claude Code; code that calls the Claude API (like `helper/claude_helper.py`) needs separate API credit from platform.claude.com.
- **Name what "done" means.** Asking for "6 tests pass and no regressed cases against the baseline" got better results than "fix the gate".
- **Commit deliberately.** Asking Claude to show the diff and the eval comparison before every commit kept baselines and docs in sync.
