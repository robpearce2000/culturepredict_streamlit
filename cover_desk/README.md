# Cover Desk (local version)

Creates a cover pack for each lesson a teacher misses, so the absent teacher does nothing.

```
absence + cover  →  missed lessons  →  where is each class up to?  →  anonymous class profile
      →  Claude writes the pack  →  Word (.docx) per lesson  →  email preview (.eml) per lesson
```

Everything is local. No iSAMS, no hosting, no real email. The **only** live service is the Claude API.

## Set up on your laptop (Windows / Mac)

You need Python 3.10 or newer (`python --version`). Get it from python.org if not.

```bash
cd cover_desk
python -m venv .venv
# Windows:  .venv\Scripts\activate        Mac/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Then create your key file:

1. Copy `.env.example` to a new file called `.env`
2. Put your Claude API key after `ANTHROPIC_API_KEY=` (from console.anthropic.com → API keys)

`.env` is git-ignored. Never email or commit it.

## Run it: one command

```bash
python run.py --absent "Mr Pearce" --date tomorrow --periods P1 P3 P5
```

By default every pack is **held for review** (see "Trust" below). For each lesson you get, in `output/<date>/`:

| File | What it is |
|---|---|
| `…_P1_mrpearce_v1.docx` | The cover pack: p1 supervisor sheet, then pupil sheet, then answers (last page) |
| `…_review.html` | The one-page review for the head of department: why it's held, where the class is up to, the accuracy verdict, the full lesson with model answers, audit trail |
| `….json` | What Claude returned (debugging) |

Emails that would be sent (cover pack, reviewer requests, welcome-back note) are saved as `.eml` in `output/outbox/`. Double-click one to open it in Outlook.

No API key yet? Test the plumbing for free with `--offline` (writes a plain pack straight from the scheme, clearly labelled as a test).

Other options: `--date today | tomorrow | 2026-12-02`, `--output some/folder`. Weekends are refused.
Cost: roughly one API call per lesson (the model/effort are set in `.env`: `COVER_MODEL`, `COVER_EFFORT`).

## Singles, doubles and how much work to set

The timetable lists one entry per 35-minute period. **Consecutive periods for the same class, back to back, are merged into one lesson**: a single is 35 min, a double is 70. Timings, clock times, the pack size and the email subject ("P1–P2, double, 70 min") all follow the real length. If the teacher is absent for either half of a double, the whole double is covered (cover can be allocated against either period).

**Packs are deliberately small, and the size scales with the lesson.** The caps are in `coverdesk/limits.py` (edit to taste) and are enforced in code, not just requested:

| | Single (35 min) | Double (70 min) |
|---|---|---|
| Pupil activities | max 2 | max 3 |
| Questions (supported sets get ~25% fewer) | max 8 | max 14 |
| Supervisor sheet words | max 230 | max 300 |
| Timeline blocks | max 4 | max 5 |
| Settle-in / pack-away | 3 / 2 min | 5 / 5 min |
| Pupil sheet | 1 side | up to 2 sides |

Marks per question are capped by set: supported 2, core 4, stretch 6. Supported classes get closed one-line questions, a word bank and sentence starters, and no extended writing or challenge section.

**Two modes** (`COVER_MODE` in `.env`, `--mode`, or `"cover_mode"` per class in `classes.json`):

| Mode | What the lesson is | Use for |
|---|---|---|
| `consolidate` (**default**) | Retrieval and practice of what the class has **already been taught**. Nothing new is introduced, so a wrong "where are they up to" guess is harmless and it never disturbs the teacher's sequence. Repeat covers step back through earlier lessons rather than repeating. Part-finished lessons aren't revised; it uses the lesson before. | Almost everyone |
| `keep_pace` | Teaches the next scheme lesson from the sheet (a short "Read" box gives pupils the facts). | A class you trust to self-study, e.g. set 1 |

The welcome-back note tells the teacher which mode was used and what to teach next. The accuracy examiner also now asks "could a non-specialist run this?": anything that makes the supervisor explain science or judge an answer is an error.

## What's in a pack

- **Page 1, supervisor sheet** (fits one page): class/room/times, pupil/EAL/SEND counts, exact words to say at the start, start-of-lesson steps, a clock-timed timeline that adds up to the lesson length, behaviour notes for this class, early finishers, "if things go wrong", end of lesson.
- **Pupil pages**: keywords, optional word bank and sentence starters, starter, tasks, challenge, plenary, with answer lines.
- **Answers page**: model answers with marks, for the supervisor.

Rules baked into the prompt and then **checked in code** (a failed check sends the pack back to Claude with the problems listed, up to 3 attempts):
timings add up exactly; supervisor sheet word limit; no equipment/practical wording; every question has an answer; all scheme keywords present; supported sets get a word bank + sentence starters; stretch sets get a challenge section. If the checks still fail after 3 tries, the pack is saved with a "Notes for the department" warning at the end and printed in the terminal.

Practical lessons in the scheme (`practical: true`) are turned into results-analysis lessons using the data you put in `practical_results`.

## Hands-free mode (the ill teacher does nothing)

```bash
python run.py watch              # checks iSAMS every minute, today + tomorrow, all day
python run.py watch --once       # one check, then exit (for Task Scheduler / cron every few minutes)
```

Each check *reconciles* iSAMS with what Cover Desk has already done, so it is safe to run repeatedly:

| iSAMS changes | Cover Desk does |
|---|---|
| New absence / new period | Plans the lessons in time order (a class missed twice gets consecutive lessons), writes packs **in parallel** (fast for same-morning absences), gates, sends |
| Cover teacher swapped | Tells the old one "CANCELLED", sends the same vetted pack to the new one |
| Absence cancelled / period dropped | Withdraws the pack, sends "CANCELLED" if it had gone out |
| Timetable change (different class) | Rewrites the pack; the email says UPDATED |
| Lesson already over (same day) | Skipped |
| Pack can't be written (API down) | Emails the reviewer "no pack for P3, arrange cover manually"; retries next check |

When all of a teacher's lessons that day are over, they get a **welcome-back note** (what was covered, how it went, what to teach next). Nothing is needed from them.

## Trust: the approval gate

Set `COVER_APPROVAL` in `.env` (or `--approval`):

| Mode | Behaviour |
|---|---|
| `review` (default) | A person approves every pack |
| `auto` | Sends immediately if everything passes |
| `auto_after:30` | Sends 30 minutes after writing unless a reviewer says no (never later than 10 min before the lesson starts) |

**Whatever the mode, a pack is held for a person if:** it wasn't written and reviewed by Claude (offline), any automatic check still fails, the **accuracy examiner** found an error, the starting point in the scheme is uncertain, or there's no cover teacher email. The accuracy examiner is a second Claude call acting as an AQA examiner: it checks every fact, model answer and mark against *your* `key_content` and the supplied practical data. If it finds errors the pack is rewritten once with those errors as instructions; if errors remain, it is held. If the reviewer doesn't act and the lesson is within an hour, an URGENT reminder goes out.

Reviewers are `COVER_REVIEWER_EMAIL` (comma-separated).

## Running it by email replies

Every email has one-tap reply buttons. The reply subject must contain `COVER <pack id>`; the system reads replies (local version: save the reply as `.eml` into `data/inbox/`, then `python run.py inbox`, or let `watch` do it; the real version will read the shared mailbox through Graph).

| Who | Reply | Effect |
|---|---|---|
| Cover teacher | `DONE` / `PART` / `PROBLEM` + a line of notes | Class position advances (PART repeats that lesson next time; PROBLEM isn't counted as taught and alerts the reviewer). Notes go in the welcome-back note |
| Reviewer | `APPROVE` / `REJECT` | Sends the pack / withdraws it and alerts "no pack, arrange cover" |

Replies are only obeyed from the right person (the pack's cover teacher, or a listed reviewer), so a forwarded or spoofed email can't approve anything.

Other commands: `python run.py status`, `review`, `approve ID`, `reject ID --note "why"`, `regenerate ID`, `feedback ID done|part|problem --note "..."`, `return-notes`.

## Tests

```bash
python -m unittest discover -s tests -v     # 35 scenarios; no API key or network needed
```

## Connect Google Classroom (read-only)

Cover Desk can read each class's Classroom stream to see where the class is up to:

```bash
python run.py --absent "Mr Pearce" --date tomorrow --periods P1 P3 P5 --source classroom
```

**One-off setup (about 10 minutes):**

1. Go to console.cloud.google.com → create a project (use your school Google account) → **APIs & Services → Library → Google Classroom API → Enable**.
2. **OAuth consent screen**: choose **Internal** if you're on a school Google Workspace (no Google review needed). Add the scopes listed in `coverdesk/adapters/google_classroom.py` (all `…readonly`).
3. **Credentials → Create credentials → OAuth client ID → Desktop app**. Download the JSON, save it as `data/.google/credentials.json`.
4. Run the command above. A browser opens the first time: sign in **as the teacher** and allow access. A `token.json` is saved next to it (git-ignored) and reused.
5. Courses are matched by class name (a course called "Year 9 Biology 9B1" matches class `9B1`). If a name doesn't match exactly one course, it stops and lists your courses; put the id in `classes.json` as `"classroom_course_id"` for that class.

**How it decides where a class is up to:** it reads the newest announcements, assignments and materials (teacher-written content only), then Claude compares them with your scheme of work and answers "last lesson taught, complete or partial, confidence, evidence". The evidence line is printed in the terminal and in the pack. A post containing a scheme lesson id (e.g. `enz-3`) is trusted outright, so you can tag posts to be certain. If confidence isn't "high" (or the stream can't be read) the pack gets a **CHECK STARTING POINT** warning, and if the class can't be matched at all that class is skipped rather than guessed.

**What it never reads:** pupil submissions, grades or comments. **Pupil names:** if the roster scope is granted, names are fetched only to blank them out of post text (`[pupil]`) on your laptop before anything goes to Claude.

**School IT note:** many Workspace admins restrict which apps can use Classroom data. If sign-in says the app is blocked, ask your admin to allow your own OAuth client (or, later, use a service account with domain-wide delegation). The consent screen type, scopes and data-protection sign-off are their call.

## Edit the data (all in `data/`)

| File | Replaces later | Edit to… |
|---|---|---|
| `schemes/year9_biology.yaml` | (stays a file) | Change lessons, keywords, facts. **The pack sticks to your `key_content`**, so keep it accurate. File name pattern: `year{Y}_{subject}.yaml` |
| `absences.json` | iSAMS absences + cover | Teacher, `date` (`tomorrow` or `YYYY-MM-DD`), periods, who covers which period |
| `timetable.json` | iSAMS timetable | Period times and one entry per period per class (doubles are detected automatically) |
| `classes.json` | iSAMS sets/profiles | Set, size, EAL/SEND **counts** and needs, behaviour notes. Set → tier is in `coverdesk/config.py` (1 stretch, 2–3 core, 4+ supported) or give a class `"tier"` |
| `posts.json` | Google Classroom (`--source classroom`) | Recent posts for the default local mode. A post with `"scheme_lesson": "enz-3"` says that lesson was taught; add `"status": "partial"` if it wasn't finished |

**Where is a class up to?** The newest post naming a scheme lesson decides: `complete` → next lesson; `partial` → finish that lesson. If one class is missed twice in a day it gets consecutive lessons. The post text is also given to Claude (e.g. "pupils muddle substrate and product").

## Privacy design

- The profile builder only passes a whitelist of fields (set, size, counts, anonymous need categories, behaviour notes). Pupil names can't reach the prompt even if the data source has them.
- The reason for absence is never read or stored.
- Free-text class posts are sent to Claude as written, so **keep pupil names out of posts** (a later version should scrub them).
- Before real use, check your school's data-protection position on sending class information to an AI provider (DPIA, data-processing agreement, API zero-retention terms).

## Code map (swap points for the real systems)

```
run.py                       the command
coverdesk/pipeline.py        the reconcile loop; build_default() wires the adapters
coverdesk/gating.py          when may a pack go out on its own?
coverdesk/examiner.py        second-pass accuracy review (ClaudeExaminer)
coverdesk/inbox.py           reads DONE/PART/PROBLEM/APPROVE/REJECT replies (later: Graph mailbox)
coverdesk/store.py           state + audit trail (JSON now, database later)
coverdesk/review_page.py     the reviewer's one-page HTML
coverdesk/adapters/base.py   interfaces: AbsenceProvider, TimetableProvider, ClassProvider, SchemeProvider, Mailer
coverdesk/adapters/local_json.py   fake iSAMS (JSON)         → later: iSAMS REST API
coverdesk/adapters/scheme_yaml.py  scheme of work (YAML)
coverdesk/adapters/mail_preview.py .eml/.html preview        → later: Microsoft Graph sendMail from the shared mailbox
coverdesk/adapters/google_classroom.py  Google Classroom reader (read-only, name redaction)
coverdesk/progress.py        where is the class up to (tags first, then the locator)
coverdesk/position.py        ClaudeLocator reads the Classroom stream; KeywordLocator for offline
coverdesk/prompts.py         the instructions to Claude (tune the style here)
coverdesk/writers.py         ClaudePackWriter (real) / OfflinePackWriter (test)
coverdesk/checks.py          the rule checks
coverdesk/docx_writer.py     the Word layout
coverdesk/emailer.py         the email text
```

To go live later you write `IsamsAbsences(AbsenceProvider)` etc. and a `GraphMailer(Mailer)`, then change `build_default()`. Nothing else moves.

## Known limits (honest list)

- **Hands-free is real, but "unattended" is earned.** Start in `review`, read the first 20 or so packs, and only move to `auto_after` once you trust them. The examiner is a second opinion from the same family of model, not a guarantee.
- `watch` is a loop in a terminal on one machine. For a school it must run as a service (or a scheduled `watch --once`) on a server or always-on PC.
- Reply handling reads a local folder; the shared-mailbox (Graph) reader, real sending, and iSAMS are still to be written against the adapter interfaces.

- The real Claude calls (packs, examiner, position-finding) and the real Google Classroom login have **not been run live** (no key or Google account in my environment). I tested both with fake clients, including name redaction and position-finding from untagged posts. Run it once and read the three packs critically before trusting it.
- Checks are mechanical. They can't verify the science: a teacher must read the first packs for accuracy against AQA, and the spec reference in the sample scheme should be verified against your spec map.
- "One page" is enforced by a word limit and tested in LibreOffice; check page 1 in Word the first time.
