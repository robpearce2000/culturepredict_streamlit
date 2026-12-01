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

Open `output/<date>/`. For each lesson you get:

| File | What it is |
|---|---|
| `…_P1_9B1_cover_pack.docx` | The cover pack: p1 supervisor sheet, then pupil sheet, then answers (last page) |
| `…_P1_9B1_cover_pack.eml` | The email to the cover teacher, with the pack attached. Double-click to open in Outlook |
| `…_email_preview.html` | The email body, viewable in a browser |
| `…_cover_pack.json` | What Claude returned (useful for debugging) |

No API key yet? Test the plumbing for free with `--offline` (writes a plain pack straight from the scheme, clearly labelled as a test).

Other options: `--date today | tomorrow | 2026-12-02`, `--output some/folder`. Weekends are refused.
Cost: roughly one API call per lesson (the model/effort are set in `.env`: `COVER_MODEL`, `COVER_EFFORT`).

## What's in a pack

- **Page 1, supervisor sheet** (fits one page): class/room/times, pupil/EAL/SEND counts, exact words to say at the start, start-of-lesson steps, a clock-timed timeline that adds up to the lesson length, behaviour notes for this class, early finishers, "if things go wrong", end of lesson.
- **Pupil pages**: keywords, optional word bank and sentence starters, starter, tasks, challenge, plenary, with answer lines.
- **Answers page**: model answers with marks, for the supervisor.

Rules baked into the prompt and then **checked in code** (a failed check sends the pack back to Claude with the problems listed, up to 3 attempts):
timings add up exactly; supervisor sheet word limit; no equipment/practical wording; every question has an answer; all scheme keywords present; supported sets get a word bank + sentence starters; stretch sets get a challenge section. If the checks still fail after 3 tries, the pack is saved with a "Notes for the department" warning at the end and printed in the terminal.

Practical lessons in the scheme (`practical: true`) are turned into results-analysis lessons using the data you put in `practical_results`.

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
| `timetable.json` | iSAMS timetable | Period times (lesson length is worked out from these) and each teacher's classes |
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
coverdesk/pipeline.py        the whole flow; build_default() wires the adapters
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

- The real Claude calls and the real Google Classroom login have **not been run live** (no key or Google account in my environment). I tested both with fake clients, including name redaction and position-finding from untagged posts. Run it once and read the three packs critically before trusting it.
- Checks are mechanical. They can't verify the science: a teacher must read the first packs for accuracy against AQA, and the spec reference in the sample scheme should be verified against your spec map.
- "One page" is enforced by a word limit and tested in LibreOffice; check page 1 in Word the first time.
