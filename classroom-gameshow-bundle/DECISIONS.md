# Decisions

Choices made while building the first edition without the owner available. Each has a one-line reason. Anything here can be changed.

## Names and branding

| Decision | Reason |
|---|---|
| **Game 2 is called Outpace**, not the working title in the brief. | The working title is the name of a long-running SEGA racing video game series, so it clashes with an existing trade mark in the same class (game software). "Outpace" keeps the meaning and found no clash in a web search. |
| **Game 1 keeps the name Over the Edge.** | A web search found no UK classroom quiz product with this name. A 1990s tabletop role-playing game uses it, but in a different product category. |
| **Product renamed Showtime: Classroom Gameshows** (owner's instruction during the build; replaces the briefed bundle name everywhere a user sees it). The wordmark is "SHOWTIME" in a marquee with a "CLASSROOM GAMESHOWS" ribbon. | Owner's choice. A web search found no classroom quiz product with this name, but SHOWTIME is a well-known US TV network brand, so always use the full name and run a UK IPO check (classes 9, 28, 41) before selling. |
| The shipped file is `dist/showtime-classroom-gameshows.html` (renamed in 1.2). The backup format id stays `classroom-gameshow-bundle-backup`. | The file name now matches the product name. The id keeps old backups loading. Backups download as `showtime-backup-<date>.json`. |
| Show-specific terms replaced: "lanes 1–4", "wildcard counters" (marked ★), "the Hunter", "Deal Round" with Cautious / Standard / Bold deals, "Final Sprint", "pass" (was "help"). | Brief's suggested terms, plus deal names that say what they do. |
| The "Lab grant" wildcard is now "Cash bonus". | Works for any subject, not just science. |
| Over the Edge set redesigned: deep-teal studio, aqua and coral light strips, sunflower shelves with a hazard-stripe front edge, a dark slate peg board with brass pegs, an "OVER THE EDGE" header sign. Geometry, tiers, peg layout and every physics constant are unchanged. | Removes the lilac-and-gold set, red shelves, white board and header sign of the TV look. The physics code was diffed against v1: the only change is the field name `mystery` → `wildcard`. |
| Outpace runner is **gold** and the Hunter is **magenta**, on a deep-indigo track with a teal home cell. | The original blue-versus-red pairing echoed the TV board. Gold/magenta also stays distinct for red–green colour blindness. Atom visuals kept, as briefed. |
| Default host named **Professor Pip** (renamed **Marty Marquee** in 1.2, see below) with curly ginger hair, glasses, a teal suit and an orange bow tie (new). | The previous default carried the owner's name and a generic look; the bow tie gives the mascot an identity that is not modelled on any presenter. All customisation options kept. |
| Showtime identity: midnight navy, tangerine, sunflower and teal; wordmark built as SVG in code; display font Lilita One, body font Nunito. | Bright, readable from the back of a room, fully offline. |
| Fonts embedded as base64 woff2 (~92 KB) rather than system fonts. | Gives the same look on every school PC; both fonts are SIL OFL. |
| Marketing and guide say "inspired by classic TV quiz formats" and never name a show. | As briefed. |
| Credits read "Game design and question packs by Rob Pearce". | The games are Rob's; remove from the About panel (`src/index.html`) and guide if he prefers. |

## Rules and gameplay

| Decision | Reason |
|---|---|
| No rule, scoring or physics changes in either game. | Out of scope for this edition. |
| Over the Edge keeps £ prize values; Outpace keeps points. | These are part of each game's existing rules. |
| **Outpace gained keyboard shortcuts** (1/2/3 deals, A or Space answer, C/W mark, H pass, Enter continue, Esc menu). | The brief asks for both games to be fully usable by keyboard; v1 of Outpace had no shortcuts. Keys mirror Over the Edge. |
| Outpace still requires "Show answer" before Correct/Wrong. | Unchanged v1 behaviour; keeps the answer visible to the class before marking. |
| Outpace gained the "pick more questions from weak topics" option. | It is a shared-bank feature now, not a rule change; off by default. |
| Outpace now logs wrong answers the moment they happen (v1 saved them at the end). | Needed so history is shared live between games and is not lost if a game is abandoned. |
| Outpace gained short synthesised sound effects (deal picked, caught, escaped, time up). No countdown ticking. | v1 was silent; sounds are original and avoid anything that imitates a TV format. |
| Outpace's catch flash is softer (45 % instead of 95 % opacity) and is off with Reduced motion. | Photosensitivity. |
| Enter starts a game from the setup card and plays again from the results. | Faster to run from the keyboard. |
| Leaving a game in progress asks for confirmation; returning to a game starts from its setup card. | Avoids losing a game by accident, and keeps state simple. |

## Question bank and data

| Decision | Reason |
|---|---|
| One active set shared by both games. | As briefed; changing it in either game or on the menu changes it everywhere. |
| Built-in packs: GCSE Combined Science starter pack (Biology 65, Chemistry 68, Physics 58, plus an all-in-one mix of 191) and Homeostasis L1 (61). | The brief's AQA-style pack, building on the v1 mixed set (all 80 of its questions are included). The v1 Homeostasis set was identical in both games, so it appears once. |
| Starter pack topics use AQA specification topic names, so a few v1 topic labels changed (e.g. "Inheritance" → "Inheritance, variation and evolution"). | Matches teachers' schemes of work; old history entries keep their old labels. |
| Built-in packs are read-only; **Copy to edit** makes an editable copy. | Updates to the product can then improve built-in packs without overwriting a teacher's work. |
| Bank manager also offers **Edit questions** for a teacher's own sets (shows the set in the paste format). | Rename and delete alone made fixing a typo awkward. |
| Backup import **merges** and never deletes. Sets match by id; history entries are counted, so importing the same file twice adds nothing. | Safe to use on a shared machine; round-trips exactly (tested). |
| History is keyed by player name, ignoring capitals and surrounding spaces, capped at 300 entries per player. | Same rule as v1. |
| Storage keys start with `cgb.`. On first run, data saved by the two stand-alone v1 games in the same browser (their sets, history, host and names) is imported once. | Teachers who used v1 on the same computer keep their work. |
| If storage is blocked the bundle keeps data in memory for the session and says so on the menu and when saving. | The page must still work. |
| Player names are remembered and shared between games. | So the same names (and history) carry across. |

## Accessibility and performance

| Decision | Reason |
|---|---|
| Every text colour pair checked against WCAG AA (`tools/check-contrast.js`, 42 pairs). Button colours were darkened from v1 (v1's green and red buttons were below 4.5:1 with white text). | Brief requirement. |
| Nothing relies on colour alone: players marked ● and ■, wildcard ★, labelled runner/Hunter tags, ✓/✗ on buttons, "◀ turn" markers, selected toggles show ✓. | Colour-blind pupils. |
| Text size Large scales everything by 1.1875 (panels are sized in rem). | Back-of-room reading. |
| Reduced motion defaults to the operating-system setting. | Respect existing preferences. |
| Graphics defaults to Low on devices reporting ≤ 2 CPU cores or ≤ 2 GB memory. Low = no shadows, no bloom, pixel ratio 1. | Older classroom PCs. |
| Render loops stop when a game is not on screen; the launcher mascot pauses inside games. | Smooth frame rate and less fan noise. |
| Outpace's camera now frames both atoms at any aspect ratio. | v1 could push an atom off-screen on a portrait tablet. |
| Outpace's HUD is a top area and a bottom dock in one flex column. | v1 positioned the help buttons at a fixed 210 px above the bottom, so they collided with the question card when the answer was shown. |
| Over the Edge speech bubble is kept below the menu bar and its tail points at the host when pushed in from an edge. | Prevents the bubble covering the menu buttons. |

## Technical

| Decision | Reason |
|---|---|
| The project lives in `classroom-gameshow-bundle/` inside the repository this session was given (a separate Streamlit project). | It was the only repository and branch available; the folder is self-contained. |
| Games run in the same page (no iframes), each wrapped in its own function scope with prefixed element ids (`ote-`, `op-`). | One file, shared fonts and Three.js, no duplicated 600 KB library. |
| A Content-Security-Policy meta tag blocks all network connections. | Guarantees "no network calls" even if a future edit adds one by mistake. |
| Automated tests run in Chromium only. | Firefox and WebKit browser builds are not available in the build environment (no downloads allowed). The code avoids features missing from current Firefox and Safari (no ES modules, no import maps, no `structuredClone`). **Manual check recommended in Firefox and Safari before publishing.** |
| Small test hooks remain in the shipped file (`CGB.games.<id>.state()` and Outpace `setTime()`). | They let the tests play the games by keyboard and shorten the 60-second sprint; they do nothing unless called. |
| `dist/` is committed. | It holds the deliverables. |

## Version 1.1: Category Clash, Hex Hunt and the new host

| Decision | Reason |
|---|---|
| **Names kept as chosen: Category Clash and Hex Hunt.** | Owner's choice. A web search found a small Etsy seller offering a kids' "Category Clash" classroom word game, and a popular daily geography web game called "HexHunt". Neither is a registered mark that I could confirm, but both are in nearby markets, so check before selling. Renaming is cheap: change the `title` in each game's `game.js`, the card in `src/index.html` and the logo in `src/shared/brand.js`. |
| Neither game copies a TV set: no blue board with gold values, no gold hexagons, no show names, catchphrases or "double" round names. The banned-term check now also covers the two formats' show and presenter names. | Same rule as the first two games: mechanics may stay, branding may not. |
| Category Clash categories are **topics** from the active question set (4 to 6, chosen automatically across subjects or by the teacher). | Topics already tag every question and drive the weak-topic history, so no new data is needed. |
| Values are 100 to 500 in five difficulty bands per category. Order comes from an optional `Difficulty:` line, otherwise from an estimate (longer, explanatory and calculation answers count as harder). | The question format has no difficulty field, and tagging 252 built-in questions by hand overnight would be guesswork; the estimate plus an override is honest and quick to correct. |
| Category Clash turns rotate between teams, rather than the winner picking next. | Fairer for whole-class play with mixed-ability teams. |
| Steals on by default; wrong-answer penalty off by default. | Keeps every team engaged without negative scores discouraging weaker teams. |
| Hex Hunt teams link opposite edges of a square hexagon board (5 × 5 or 6 × 6); the hexagon's winner picks next. | Equal-sized classroom teams need an even contest. On a hexagon board one team always connects, so a round can never end without a winner. |
| Hex Hunt letters come from the answer's first letter, ignoring "a", "an" and "the". Answers starting with a number or symbol, "Any two: ...", or yes/no/true/false are left off the board. | These would make meaningless clues. 148 of the 191 starter-pack questions qualify (53 of 61 in Homeostasis L1), plenty for a 36-hexagon board. |
| If nobody can answer a hexagon, it gets a fresh question (and possibly a new letter). | Stops a board stalling on a question nobody knows. |
| Wrong answers in both new games are logged against team names, in the same shared history. | The brief's cross-game tracking works for teams as well as individuals. |
| **Pip redrawn in 2D (SVG)** instead of improving the 3D model. | A smoothed, cel-shaded 3D version was tried first: it was better than the blocks but still looked like a stiff mannequin, and its outlines disappeared against the dark sets. A flat ink-outlined cartoon matches the Showtime logos, reads clearly from the back of a room and costs no WebGL on the launcher. All customisation options and gestures were kept. |
| In Over the Edge Pip now stands in front of the 3D set in the bottom-right corner, and fades out when a setup or results card would cover him. | He no longer depends on the camera angle, and never peeks out from behind a card. |

## Version 1.2: Pre-launch polish

| Decision | Reason |
|---|---|
| **Host renamed Marty Marquee.** A saved default name of "Professor Pip" is changed to the new default; a name the teacher typed is kept. The CSS classes were renamed from `pip-` to `host-`. | "Professor Pip" is an existing character (the headmaster bear in the Badanamu children's learning brand). "Marty Marquee" ties in with the marquee wordmark, and a web search found no character, product or presenter of that name. |
| **One team palette for every game:** Team 1 blue ●, Team 2 orange ■, Team 3 purple ▲, Team 4 teal ◆ (`shared/teams.js`, `--team0`…`--team3`). Each colour has a text shade for light panels and a light shade for the dark boards. | Team 1 now looks the same in every game. Blue/orange stays distinct for the common colour-vision types, and the shapes mean nothing relies on colour. Hex Hunt's edges and owned hexagons use the palette, with white letters for contrast. |
| **"Team" everywhere** in the interface, guide and listing (code keeps its internal `players` names). Team names are stored once (`cgb.teams`) and prefill every game; on first run the names saved by any older game are carried over. Old "Player 1/2" defaults become "Team 1/2". | Consistent wording, and teachers type names once. |
| **Difficulty tags written by hand** for all 252 built-in questions (1 = recall of a single term, 5 = multi-step explanation or calculation). Every topic in every pack covers all five levels. Within a topic the questions are grouped by level in the pack text. | Category Clash rows now match their points. Grouping keeps the pack readable; games shuffle anyway. |
| **Category Clash fills rows in two passes:** first each row takes a question of exactly its level, then any empty row takes the nearest level left, then any question left. Untagged questions get a level from the estimator's order within the topic. | A short level never uses up another row's question, and old sets without tags behave as before. |
| **Outpace marking matches the other games:** Correct (C) and Wrong (W) work at any time; marking shows the answer with a ✓/✗ verdict for 1.3 s (0.9 s in the sprint, where the clock keeps running) before play moves on. Show answer (A) stays as an option. | Faster to run and consistent. The pause lets the class read the answer. |
| **Outpace track:** a HOME finish post with a sign, the number of steps to home on every tile with chevrons pointing home, and a camera that frames the whole track from the finish post to the Hunter's furthest start, set at the start of each round. Tags are about 70% larger. | Readability from the back of the room. Rules, distances and timings are unchanged. |
| **Setup cards share one layout:** two columns on screens 1000px and wider, one column below; the Start button stays at the bottom of the card. If a card would need scrolling, it first tightens its spacing, then closes "How to play" (one click opens it), then shrinks the logo and the topic list. Over the Edge's card stays clear of its score panel. | Every card fits without scrolling at 1920×1080, 1366×768 and 768×1024, with normal and large text. The order follows the brief's preferred approaches. |
| **Over the Edge host is sized to the gap beside the machine.** The machine's on-screen outline (bottom shelf with its front edge, lanes, peg board, header sign) is worked out for the current camera shot, including the sway. Marty shrinks at once for a closer shot and only grows back after the camera has settled. If the gap is too small for a 140px figure he is hidden rather than allowed to overlap. | He never covers the machine at any size or in any shot; the sweep checks it on every Over the Edge screenshot. |
| **Corner host in the other three games** (head and shoulders, with a caption bubble): in Category Clash and Hex Hunt he sits in a bar along the bottom, above the question overlay, whose content keeps clear of the bar. In Outpace he sits in the top panel's own row. On the results screens he sits at the top of the card. Captions cover the start, correct, wrong, steals, star tiles, round wins and the final result. No voice. | The bar and the panel row are part of the layout, so he cannot cover the board, track, questions or controls; the sweep checks overlaps too. |
| **Question-set dropdowns use short names** ("Combined Science: Biology"); the full name is in the tooltip and the count is in the field label. | The long names were cut off. |
| **Review request:** "Enjoying Showtime? A short review on Tes helps other teachers find it. Thank you!" at the foot of every results screen, as plain text with no link. | Unobtrusive, and the file stays free of links. |
| **Launcher on laptop screens** (1000px+ wide, up to 860px tall): a slightly shorter hero so the "More shows coming soon" strip is fully in view at 1366×768. At 1920×1080 it is in view; on a portrait tablet it starts below the fold and is reached by scrolling. | Never a sliver at the bottom edge. |

### Testing

| Decision | Reason |
|---|---|
| **Test build and product from one source.** Code between `@test-only` and `@end-test-only` markers (seeding and shortcuts) goes into `test-build/showtime-test.html` only. `build.js` makes the product by removing those blocks and stops if any test code is left; a test checks that the product equals the test build minus those blocks. Read-only `state()` and `layout()` hooks stay in the product. | Tests can jump to the final round or set the sprint clock, but nobody can in the shipped file. The read-only hooks change nothing and let the full playthroughs run on the shipped file. |
| **Seeded play:** every random choice that affects play (question order, boards, counters, physics nudges) goes through `CGB.random`, which tests seed (default 20261004, or `SEED=n`; the seed is attached to each test result). Purely visual randomness stays on `Math.random`. | Failures reproduce exactly. Seed 99 failing every time while 20261004 passed is how a weak jackpot test was found and fixed. |
| **Over the Edge simulation runs in fixed 1/60 s steps** (up to 4 per frame), and counter releases and the settle wait use simulation time. Tests can stop the clock and step it. | The same inputs give the same physics at any frame rate. On slow PCs the game catches up better than before (up to 0.067 s per frame, was 0.033 s). No physics constant changed. |
| **Gameplay tests:** low graphics and a 960×600 window. Over the Edge rounds use the manual clock. One full-length game of Over the Edge and one full game of Outpace (with the full 60-second sprint) run at High graphics on the shipped file before every push (`npm test`; tagged `@hq`). `npm run test:quick` skips those two and the screenshot sweep. | Rules don't depend on screen size or shadows, so this is several times faster. The High playthroughs still cover the shadow and glow code paths. |
| **The build is skipped when nothing in `src/` has changed** (`node build.js --force` rebuilds anyway). Playwright runs the build before every test run. | No stale files, no wasted rebuilds. |
| **The screenshot sweep** runs at full quality on the test build and jumps straight to the Over the Edge final (Round 1 is screenshotted in its own batch). It now also checks that each setup card fits, that the Over the Edge host never overlaps the machine, that the coming-soon strip is never cut off, that no card or panel block has text spilling out of it, and that the 3D scene is really drawn (it measures the share of lit pixels on the canvas with the page's own overlays hidden). | Shorter batches, the same coverage. The last two were added after reviewing the screenshots by eye found a portrait-tablet Outpace screen with an empty scene (the fog hid the whole track once the camera pulled back to fit it) and a squashed Over the Edge question card; the old checks passed both. |

## Version 1.3: Class mode

| Decision | Reason |
|---|---|
| **Whole class is the default mode in every game**, with a Whole class / Small group switch at the top of each setup card. The choice is remembered per game (`cgb.<game>.mode`). Small group mode is unchanged and its tests still pass. | The brief says whole-class play is what schools buy it for. Teachers who want the old two-team game are one click away. |
| **One shared core (`shared/classmode.js`)** runs the loop in all four games: question with an optional countdown (Off, 20, 30, 45, 60 s) → Space or time up → "3, 2, 1, show me!" → mark teams with 1–6 (or click a panel; C all correct, W all wrong) → Enter reveals the answer and applies the result → U undoes until the next question starts. | One set of keys and one look to learn. Marking six teams is seven key presses; the tests time it. |
| **Team rule** shown in every setup card and the guide: "a team is correct only if its whiteboards agree on a correct answer, or if you judge it correct." | Keeps every pupil answering, and the teacher keeps the final say. |
| **Captains rotate every question.** The screen names the team (or the choosing team) and says "Captain: swap to the next person". | The brief's rotation, without the software needing pupil names. |
| **Six teams, two new colours:** Team 5 pink ⬢ (#DB2777) and Team 6 green ✚ (#65A30D), checked for WCAG AA like the first four. | Six groups of five suits a class of 30. Shapes keep the teams distinct without colour. |
| **Session lengths:** Starter (~10 min), Plenary (~20) and Full lesson (~40). Category Clash: 4×3, 5×4 and 6×5 boards. Hex Hunt: one 5×5 round, one 6×6 round, best of three 5×5. Outpace: 1, 2 or 4 deal rounds then the sprint. Over the Edge: 8+4, 14+8 and 28+14 questions. | Sized from timed test games at about 40–60 seconds per whole-class question. |
| **Over the Edge: every correct team earns a counter (two each in the final).** Their captains choose lanes in turn and the counters are released 0.35 s apart, so the whole drop finishes in one short sequence. R picks random lanes for every waiting team. | Measured in the test with six correct teams: 7.1 s from confirming the marks to the shelf settling, inside the brief's 10 s. Timing is in simulation seconds, so it is the same on any PC. |
| **Over the Edge attribution: the shelf is split into four quarters, one under each lane. A quarter belongs to the team whose counter last landed there, and a counter pushed off the edge pays the owner of the quarter it fell from.** Prize labels show the team's colour and shape. | Simple to explain ("your lane, your money"), visible on screen, and a team can take a quarter back by dropping into it. A counter from an unowned quarter pays nobody. |
| **Over the Edge wildcards with more than two teams:** Bonus gives that team an extra counter to drop; Steal takes up to £150 from the leading team other than the thief. | The two-team rules had no single "other team". Taking from the leader also helps the teams behind. |
| **Over the Edge final:** the whole class plays for the jackpot together, two counters per correct team. Jackpot difficulty is unchanged. Undo is allowed until the first counter drops; after that the marking stands. | A counter that has fallen can't be put back without breaking the physics. |
| **Over the Edge catch-up:** at the start of the final, if the leader has at least £200 and the last team has half the leader's money or less, the last team drops one extra counter first, with a "Catch-up counter" badge. | Light and visible; it can't change the order on its own. |
| **Outpace: the whole class is one runner.** The class votes on the deal with 1, 2 or 3 fingers and the teacher presses the majority. If at least half the groups are right, the runner moves a step; otherwise the Hunter gains a step. The screen says "4 of 6 groups correct". The step happens at once (and undo reverses it); a caught or home result waits for Enter. | The brief's rule. Waiting for Enter means a marking slip can still be undone before the round ends. |
| **Outpace Final Sprint target = max(3, ⌈groups × p⌉), where p is 1.5, 2 or 2.5 depending on the average deal (up to 500, up to 900, more).** Each correct group adds one. The sprint has no countdown and moves on 1.4 s after marking. | In 60 s a class gets through about five questions. With half the groups right on each that is about 2.5 per group, so the targets run from comfortable (cautious deals) to hard (big deals), like the small-group sprint. |
| **Category Clash: the choosing team wins full points if correct, every other correct team wins half, wrong answers lose nothing.** The ★ tile doubles both. Steal and penalty options are Small group only. Each tile shows "4 of 6 correct" afterwards. | The brief's rule. With no losses, a weak team never goes negative. |
| **Category Clash catch-up:** at the start of each new pass round the teams, if the last team is at least one top tile (the bottom row's value) behind the leader, it chooses first, with a "Catch-up pick" badge. | Twice the top tile was tried first but could never trigger with two teams on a short board. |
| **Hex Hunt: two halves of the class.** After "show me" the teacher enters each half's share correct (0–100% in 10% steps; keys 1/2 and ← →). The higher share wins the hexagon; a tie goes to the half that chose it, unless both are 0%, when nobody wins it. Edge-to-edge rules are unchanged. | The brief's rule. A 0–0 tie giving a hexagon away for no right answers felt wrong. |
| **Misconceptions summary** on every class results screen: the questions with the lowest share of correct teams, under "Reteach these". Only team-level shares are kept; nothing about individual pupils. Wrong answers still go into each team's shared history (undo removes them). | Useful for the next lesson with no pupil data. |
| **Host reactions in captions** ("Five out of six teams! Brilliant!") with a matching gesture. The brief says "Professor Pip"; the host is Marty Marquee since 1.2. | Same idea, current host. |
| **Setup cards with class options:** if a card still doesn't fit after closing "How to play", it goes to a tighter layout, then to two columns on screens 640px and wider. Over the Edge's team board is hidden until the game starts. | All class setup cards fit at all three sizes with six teams, with normal and large text. |
| **Teacher guide is now five pages** with a "Running it with a class" page. The page limit in `make-guide.js` is 2–5. | The class page needs a full page; the rest was condensed. |
| **Tests:** `tests/classmode.spec.js` plays a full class game of Over the Edge, Outpace and Category Clash with 2, 4 and 6 teams, and Hex Hunt with its two halves (Hex Hunt only has halves). It checks scoring, undo, catch-ups, the misconceptions list, marking time and the drop time. The screenshot sweep adds class screens with six teams and fails if a team name is cut off. | The brief's checks, run in `npm run test:quick`. |

## Version 1.4: Simpler setup, subject choice and host menu (Job 1)

| Decision | Reason |
|---|---|
| **One set of rules: the whole-class rules, for 2 to 6 teams.** The Class / Small group switch is gone, and the two-team turn-taking code (single questions for one team, steals, passes, buzzing in, the per-team chute) has been removed rather than hidden. Two teams play exactly as a class does, so a pair or a tutoring session is simply "2 teams". | The brief asks for the clearest single behaviour. Both teams answering every question is clearer and fairer than taking turns, needs no extra rules for steals or passes, and keeps one tested code path per game. |
| **Over the Edge with two teams:** both answer, each correct team wins a counter and picks a lane; the shelf-quarter rule decides who is paid. The old steal-on-a-wrong-answer step is gone. A wildcard steal takes from the other team. | Same as the class game, so nothing to explain twice. |
| **Outpace with two teams:** the pair (or the two teams) are one runner; "at least half the teams correct" means at least one of the two. The old two-player Deal Round (each team its own deal), turn-taking sprint and passes are gone. | Outpace's class version is the one schools buy it for; a single runner is also the clearest race for two. |
| **Category Clash with two teams:** the chooser wins full points, the other team half if also right. No steals, no penalty. | Same rule at every size. |
| **Hex Hunt stays two halves** (it has two edges), so its setup shows "Two halves of the class" instead of a team count. Two teams are just two halves; the teacher enters 0% or 100% for each. | The board only has two sides. |
| **Fixed settings, one per game, chosen for about 20 minutes with a class:** Over the Edge 14 questions then an 8-question final (the old Plenary); Outpace two Deal Rounds then the sprint (old Plenary); Category Clash 5 categories × 5 rows, 100 to 500 (the classic board, about 25 questions); Hex Hunt one round on a 6 × 6 board (old Plenary). The countdown before "show me" is always 20 seconds. The jackpot is fixed at Normal (12 units back, 0.6 heavy). The star tile is always on. | The brief: one well-chosen default each. 20 minutes is the length that fits as a plenary and still gets through the whole game. The teacher can always wait before pressing Space, or end early. |
| **"Pick more questions from weak topics" is now automatic.** Every question picker leans towards topics the playing teams got wrong before: about a third of the time it picks from those topics when any are left (the old checkbox used 60%); Category Clash prefers a previously-missed question among those that fit a row's difficulty; Hex Hunt shuffles those topics a little earlier. | Cheap to keep and useful. A lighter weighting than the old option, because it is now always on and should never make a game feel repetitive. |
| **Team names sit behind "Edit team names"** on every setup card (a closed details section), and are still shared between games. Outpace's class name (shown on the runner) is in the same section. | The card stays to one choice. |
| **The setup card shows the questions in use** ("Combined Science: mixed · Combined Science · AQA · 191 questions") with **Change**, which goes back to the menu and puts focus on the subject choice. When the subject has no questions yet, the line says so and Start is disabled (Enter does nothing). | The question set is chosen on the main screen; the card only reports it. |
| **Subject and exam board on the main screen**, in the space between the wordmark and Marty, above the game cards. Eight subjects as chips: Biology, Chemistry, Physics, Combined Science, Maths, English, History, Geography; AQA or Edexcel; and the Questions list for that subject next to the Question bank button. Subjects with no sets yet have dashed chips. Remembered as `cgb.subject`, `cgb.board`, and the set in use for each subject as `cgb.activeSets`. The bank exposes `CGB.bank.subject()`, `board()`, `subjectLabel()` and `onChange` for Jobs 2 and 3 (Outpace's look, Category Clash's topics). | The brief asks for the subject first and for a stored choice both games can read. Keeping it in the hero leaves the game cards and the coming-soon strip where they were at 1366×768. |
| **Built-in pack subjects:** the mixed Combined Science pack is under Combined Science; the Biology, Chemistry and Physics packs are under both Combined Science and their own subject; Homeostasis L1 is under Biology and Combined Science. Default subject: Combined Science, AQA. | The packs are Combined Science content, which also suits separate-science classes for those topics. The default shows the most questions. |
| **Exam board filter:** every built-in pack is marked AQA. A pack with a board is hidden only when the chosen subject has at least one pack for the chosen board; until Edexcel packs exist, choosing Edexcel shows the AQA-style packs with the note "The built-in packs are AQA-style. Edexcel packs are coming soon." Teachers' own sets have no board and always show. | The brief: show the choice, keep it simple, filter once board-specific packs exist. Hiding every pack under Edexcel would leave nothing to play. |
| **Teachers' own sets carry a subject.** A new set takes the subject chosen on the menu (changeable in the form); the bank list has a Subject list on each own set to move it. Sets saved before 1.4 have no subject and show under every subject until given one; the set that was in use stays in use. Backups carry the subject of each set and the set in use per subject. | Nothing a teacher already made disappears after the update. |
| **Subjects without a built-in pack** say "Built-in Maths packs are coming soon. For now, add your own Maths questions in the Question bank." on the menu, in the Question bank and on the setup cards. | The brief's friendly note. No new packs were written (out of scope). |
| **Customise the host** is a button directly under Marty on the main screen. It opens a dialog with a live preview of Marty (he waves, and presents after each change) and the same options as before; changes save at once and apply in every game. Removed from Over the Edge's setup. | The brief. The preview replaces Over the Edge's machine as the place to see the change. |
| **The game cards' text on the main screen** now describes the class rules (every team answers). The launcher no longer has a separate "Questions in use" bar; the About button joined the settings row. | The question set lives in the subject panel now. |
| **Over the Edge's side panel** lost the two big score cards and the event feed (both were hidden in class play); the team board and keys line are always the class ones. | They belonged to the two-team game. |
| **Tests:** a new `tests/setup.spec.js` covers the simple setup cards, the subject and exam board choice (filtering, remembering, a subject with no pack, a teacher's own set, older sets without a subject) and the host menu. Gameplay helpers now drive the class round in every game. "Remembered between sessions" is tested by starting a fresh browser session with exactly what the page stored: reloading a file:// tab straight after a save, or opening a second tab, does not reliably see the newest save in Chromium, which a teacher closing and reopening the file never runs into. | Deterministic tests of what the brief asks. |

## Version 1.4.1: Ten-minute games

| Decision | Reason |
|---|---|
| **Each game takes 10 minutes at most with a class.** A whole-class question takes about 40 to 50 seconds: the 20-second countdown to think, talk and write, "3, 2, 1, show me", marking and reading the answer. Over the Edge 6 questions then a 4-question final (about 8 minutes with the drops); Outpace one Deal Round (6 to 10 questions) then the 60-second Final Sprint (6 to 9 minutes); Category Clash 4 categories × 3 rows, 12 questions (about 8 minutes); Hex Hunt one round on a 4 × 4 board (8 questions on average, 12 or fewer 9 times in 10). | Rob's lengths. Each fits a starter or plenary, or two games in one lesson. |
| **Category Clash's three rows are worth 100, 200 and 300** and take questions tagged Difficulty 1, 3 and 5, so the board still runs from easiest to hardest. The catch-up pick goes to a team at least one top tile (300) behind. | The full range of difficulty on a shorter board. |
| **Over the Edge's jackpot is set for the number of teams.** Every correct team drops two counters in the final, so six teams push far harder than two. With the old Normal setting and the new 4-question final, whole seeded games with the real physics (each team right 45–80% of the time, captains mostly aiming at the middle lanes in the final) won the jackpot 0% of the time with 2 teams, about 20% with 4 and about 67% with 6. The jackpot now starts this far from the edge and is this heavy to push, by number of teams: 2 teams −22 (it starts hanging a little over the edge) and 0.4; 3 teams −13 and 0.4; 4 teams 4 and 0.4; 5 teams 11 and 0.5; 6 teams 15 and 0.6 (units back from the edge; weight compared with a counter of its size). Measured over 40 games each: 55%, 50%, 50%, 57% and 48%. In most games that miss, the jackpot ends right at the edge. | "Close and winnable about half the time" at the new length, whatever the size of the class. A test-only hook sets the jackpot for tuning; the tuning script plays complete games in a browser. |
| **Outpace's Final Sprint target is 2, 2.25 or 2.5 steps per team** (rounded up, at least 3), for a pot of up to 300, up to 600 or more. With one Deal Round the pot is that deal: Cautious banks 300 (150 if caught), Standard 600 (300), Bold 1,000 (500). A model of the sprint (3 or 4 questions in 60 seconds most of the time, sometimes 2 or 5; each team right 45–80% of the time) gives win rates of about 60%, 45% and 35% for those targets, for 2 to 6 teams. | About half overall, and a bolder deal still makes the sprint harder. The old targets assumed about five sprint questions, which is too many once teams discuss and write. |
| **Hex Hunt's rules are unchanged on the 4 × 4 board.** A simulation of 4,000 games with the game's own board, neighbours and win test (halves of similar ability, shares to the nearest 10%, ties to the chooser, sensible but imperfect picking) gave: Team 1 wins 49–50% whether it or Team 2 picks first; the stronger half wins about 70%; in about a quarter to a third of games the losing half had been one hexagon from winning. Alternating picks instead of "winner picks next" made games a little closer (36%) but took 1.4 more questions and changes a core rule, so it was not used. | The board is already fair and close at this size. |

## Overnight Part 1: Outpace

| Decision | Reason |
|---|---|
| **Ported from the prototype (`outpace-reference.html`, built from 1.3.0) into `src/`**, onto the current single-mode game: the performance changes, smaller Deal Round tags, the side-column Final Sprint, the immediate win and the six subject looks. Its "Subject look" setting was not brought across. | The brief. The setup work removed per-game settings; the look follows the main-screen subject. |
| **Performance:** the render resolution is capped at 1.25× (1× after the second automatic step-down); no shadows at all (the racers float above the track, so shadows added little and cost a shadow pass every frame); the name tags are measured only when their text, the round or the window changes, never every frame, and are moved with a transform only when their position changes (the prototype still moved them with `left`/`top`, which lays out the page every frame); the clear area for the tags is recalculated when a HUD panel changes size as well as every sixth frame. **Automatic step-down:** if the average frame takes over 26 ms for two seconds, quality drops one level: first the bloom glow goes, then the resolution drops to 1:1; it never steps back up during a session, and the Graphics setting itself is untouched. | The brief's causes, plus the remaining layout cost the prototype left. |
| **Frame rate measured** at 1366×768 in the Deal Round on the test machine, which has no graphics card and draws with a software renderer (so real laptops are many times faster): High 6.0 fps before, 8.8 fps after (about 45% faster); Low 8.2 before, 9.1 after. The automatic step-down engaged on this machine, as intended. Recorded by `tests/outpace.spec.js` with each run. | The brief asks for the result to be recorded. A real-GPU measurement on Rob's laptop is in the release checklist. |
| **Subject looks:** Science (atoms; Biology, Chemistry, Physics and Combined Science share it), Maths (a gold dodecahedron with π √ ∑ x² % orbiting; the Hunter a spiky double octahedron with ∞ × ÷), English (an open book with letters; an ink blot with ? ! …), History (an hourglass with Roman numerals; a ticking clock), Geography (a globe with compass points; a storm cloud), and General (a star; a spiky comet) for any other subject. Each look has its own track-tile colour, background and floor pattern (hex grid, graph paper, ruled lines, stone, contours, stars). The runner is always gold and the Hunter always magenta. The look changes as soon as the subject changes on the main screen, and old models are freed when it does. The orbiting symbols are drawn with the display font and redrawn once the font has loaded. The General look's star floor is a fixed pattern rather than random. | The brief, made consistent with the codebase. |
| **Final Sprint on screens 900px and wider:** the question card is a column on the right (up to 440px, 36% of the width); the camera framing, the picture's offset and the name tags are centred in the space to its left. Below 900px wide (portrait tablets) the card stays at the bottom with the race above it, as before. | The question no longer covers the racers. |
| **Win as soon as the target is reached:** when the marking takes the class to the target, the clock stops at once and Marty says "Target reached!"; after 1.6 seconds (the undo window, as long as the usual pause between sprint questions) the escape sequence plays. Undo within that window takes the step back and restarts the clock. | The brief's interpretation. |
| **Deal Round tags** (class name, HUNTER, HOME) are about 40% smaller while the whole track is in view; the Final Sprint close-up keeps the large ones. | The brief. |

## Overnight Part 2: Over the Edge, Category Clash and Hex Hunt

| Decision | Reason |
|---|---|
| **Over the Edge drop order is random for every question and shown on screen** (an ordered list "1st, 2nd, …" in the lanes message, and "Drops 1st" on each team's card, the current team highlighted). It is drawn with the seeded random source, so tests can reproduce it. | The brief: no team always drops first. |
| **Over the Edge is turn by turn again: whatever comes over the edge during a team's drop is that team's to keep** (Rob's rule, as the game first worked). In Round 1 the correct teams take turns in a random order shown on screen: a captain picks a lane, the counter drops through the pegs (about 2.5 s), the shelf finishes its next push, and every counter that falls in that time pays that team. The next captain can choose a lane while the previous counter is still dropping; it is released the moment the turn ends. The final still drops together, because every counter there goes to the class pot. | In 1.3 the class-mode brief's 10-second drop led to every team's counter dropping at once, which made "your drop" meaningless; the overnight "nearest counter, shared out" rule tried to patch that and was not wanted (no sharing). Measured: a turn is about 3 s (sometimes 6), so six teams take about 24 s of machine time per question against about 7 s dropping together; with captains choosing ahead, whole timed games (the game's own clock plus 38 s of classroom time per question and a minute for the intro and results) take about 8.6 minutes with 2 or 4 teams and 9.3 to 10.0 with 6; Rob is happy for big groups to run a little over 10 minutes. Who wins most is down to where counters land (12 six-team games, all correct: teams from −32% to +62% of the average), but dropping first is no advantage: counters per drop by place in the order 0.44, 0.58, 0.56, 0.74, 0.46, 0.40. |
| **No huge payout on the first drop of the game: the machine starts emptier at the front** (the starting counters stop four counter-widths short of the edge, not one). | The first counter of the game was landing on a pile already hanging over the edge. With turns, a front three widths short still gave the first drop of every question about double (1.33 against about 0.7) and the first drop of the game 2.5 against 1.6; four widths short removes it (first drop of the game 0.0 against 0.3; the first place in the order 0.44 against 0.40–0.74). The cost is about a third less prize money (3.2 counters won per six-team question, was 4.9). |
| **The jackpot was retuned after the fairer rule** (less is pushed off early, so 4 teams found it harder): 4 teams now start the jackpot 8 back from the edge (was 4 forward) and 3 teams 12 back (was 13). Measured with the same whole-game script: 2 teams 54% (24 games), 3 teams 58% (24), 4 teams 57% (30), 5 teams 45% (20), 6 teams 60% (20). Rechecked after the return to turn-by-turn drops and the emptier start (20 games each): 2 teams 45%, 4 teams 65%, 6 teams 40%, all within the sampling noise of about ±11 points, so the settings were kept. | "Winnable about half the time." |
| **Flicker under the OVER THE EDGE sign fixed:** the teal side columns ran up into the sign's box with their fronts on exactly the same plane as the sign's (classic z-fighting); they now stop just under it. The neon strips on the columns, the sign's aqua strips, the glass front (which overlapped the lane blocks 0.005 apart), the tray rails, the background pillars' light strips and the two lost-counter plates on the floor were all moved apart. A test-only check (`CGB.test.ote.coplanar()`) lists any two fixed boxes or planes whose faces share a plane and overlap; it now returns nothing and a test keeps it that way. | The brief. |
| **Counters are a little less mirror-like:** the edge metal is less metallic and slightly rougher, the faces less metallic, the studio reflections on both turned down, and the face artwork a shade darker, so the pile shows its detail instead of glaring white. | The brief. |
| **Question tiers, built from how exam boards grade demand.** Three tiers, set by the most demanding thing a question asks: **1 Recall** (one fact, name, term or number: Name, State, Which…?), **2 Describe and apply** (a definition, a process or test and its result, an equation to recall, several facts, or a one-step use of a rule: Describe, Give), **3 Explain and extend** (a reason, a comparison, a calculation where the equation isn't given, an unfamiliar context, or Higher-tier-only content: Explain, Why, Compare, Calculate). This follows the GCSE assessment objectives (AO1 knowledge, AO2 application, AO3 analysis), the boards' command words, and the Foundation/Higher split, which is what makes a question harder in a mark scheme, rather than how long its answer is. | The old 1–5 scale was tagged by feel and was inconsistent ("What is osmosis?" was 5, "What is the resultant force at constant velocity?" 5, while multi-step calculations were 3–4). Three tiers map one-to-one onto Category Clash's three rows and are easy for a teacher to apply. |
| **All 257 built-in questions were re-tagged by hand** against that rubric, and every topic has at least one question at every tier (a test checks it): 76 at tier 1, 126 at tier 2, 55 at tier 3. Five questions were added to existing topics that had no tier-3 question (Chemical analysis, The atmosphere and resources, Nervous vs hormonal, Nervous system): no new packs. | The brief: each topic must fill its column at every tier. |
| **Untagged questions get a tier from their wording** (command words, a calculation from two quantities, an equation, answer length). It matches the hand tags exactly 66% of the time and within one tier 97% of the time, so teachers' own sets work without tags but are better with them. `Difficulty: 1–5` lines in older sets still work: 1–2 count as tier 1, 3 as tier 2, 4–5 as tier 3. The tiers are explained in the Question bank help ("Which tier is a question?") and the teacher guide. | Teachers' existing sets keep working. |
| **Category Clash columns are topics within the main-screen subject,** never subjects. The setup card has **Topics**: choose up to four (remembered for each question set), and any not chosen are picked each game from topics with a question at every tier, spread across Biology, Chemistry and Physics for Combined Science. The default is "picked for you each game". A topic too small to fill every tier is marked "(few questions)" and borrows the nearest tier. | A fresh board each game unless the teacher wants particular topics. |
| **Hex Hunt letters:** the letter is the first letter of the answer's first significant word ("the", "a", "an" skipped, and "in/on/at/from" before a place, so "In the right atrium" is R). Answers that start with a pronoun or link word ("It decreases", "To stop…", "About 80%"), numbers, formulas or equations, "Any two…" lists, yes/no/true/false, explanations of more than ten words, or whose main part runs over five words never go on the board. Every built-in answer was audited (a test checks every question that can appear); each built-in set still has at least 16 usable answers (Combined Science Physics has 18, the fewest). | The brief: the letter must truly be where the answer starts. |
| **The gold outline is the keyboard cursor,** so it now appears only once the arrow keys (or Enter) are used, with a small hint ("Gold outline: your keyboard choice · Enter pick"). The first key press shows it without moving it; clicking a hexagon hides it again. | Its purpose was unclear when it was always showing. |
| **Hex Hunt marking is one press:** two big buttons, one per half ("had more right"), and **Neither**. Pressing one marks the question at once (keys 1, 2 and N); Undo (U) is kept. A level count goes to the half that chose the hexagon (the hint says so). The half that lost (both, for Neither) has the question saved to its weak topics; Neither puts it on the "Reteach these" list. | The brief. Percentages took longer to enter than to judge. |

## Overnight Part 3: Start game, steady camera, home screen and a nameless host

| Decision | Reason |
|---|---|
| **A "Start game" button (Enter) in all four games**, shared code with identical wording and style, shown over the game screen after setup. Only Over the Edge started a countdown straight after setup, but every game has a countdown, so all four get the same step: nothing ticks and nothing can be picked until it is pressed. It also takes Space, a click or a tap; Esc still leaves. | The brief: the same button in every game with a countdown, and a moment to explain the rules and get whiteboards out. The tests skip it by default with a test-only flag (it has its own test); the full-graphics playthroughs on the shipped file press it. |
| **Over the Edge's camera is still while the setup card (or the Start game button) is showing:** one fixed view of the machine, set at once, with no sway and no cutting to the peg board for the decorative drops behind the card. Normal camera moves start with the first question. | The brief. |
| **Home screen:** the subject panel ("Your class": Subject, Exam board and Questions as compact dropdowns, and the Question bank button) is on the left, the SHOWTIME wordmark in the middle and the host on the right. On tablets the wordmark and host share the top row and the panel spans the width below. The dropdowns are native selects, which work with mouse, touch (the device's own picker) and keyboard without any custom code. | The brief. Native controls are the most reliable on interactive whiteboards and tablets. |
| **The host's bubble sits in the page flow above his head**, centred with its tail pointing down, so it cannot overlap him at any size; a test checks the bubble against the host's box and drawing at all three sizes. It says "Choose your subject, then pick a game!". | The brief. |
| **Twinkling bulbs:** each of the 34 bulbs dims briefly on its own cycle (2.6–4.8 s, staggered start), so they never flash together; with reduced motion (the setting or the operating system's) they stay lit and still. | The brief. |
| **Play buttons say "Play"** (with "Play Over the Edge" and so on for screen readers) and have a fixed height, so all four are exactly the same size. | The brief. "Play Category Clash" wrapped to two lines. |
| **The host is nameless by default.** No name label, no "I'm …" introductions, an empty name box with "No name (optional)" in the customiser. A name typed there appears as the label on his bubbles everywhere; clearing it makes him nameless again. A saved name that is just one of the old defaults counts as no name; those old names are stored reversed in the code, so no default name appears anywhere in the shipped file (a test checks). | Rob's addition to the brief. |

## Overnight Part 4: 3D upgrade (presentation only)

| Decision | Reason |
|---|---|
| **No rules, rounds, scoring or question flow changed.** Every moment is drawn on top of the existing game state; the question and its countdown start exactly when they did before (the ★ tile's countdown starts after its moment). | The brief. |
| **Outpace, the set:** chunky step tiles with a raised, lighter top (a bevel) whose colour follows the subject look, side rails and a plinth along the track; a finish arch (pillars, a beam with bulbs, the HOME sign) at home; two lighting rigs over the track with soft light beams; a neon line along the back. The Final Sprint, which had no track at all, now has one marked in steps to go (1 next to home), with its own arch at the target, and a countdown clock built into the set over the track. | "A thin track in a mostly empty scene." |
| **Outpace, cost:** no new lights and no shadows; the arch bulbs and the confetti are single instanced meshes (one draw call each); the see-through light beams (the costly kind of drawing) only show at High graphics and switch off with the first automatic step-down; a full-screen backdrop that was tried cost about 10% and was dropped. Measured on the test machine's software renderer at 1366×768 in the Deal Round: before 9.3–9.8 fps, after 8.6–8.9 fps; measured with the same (wide) framing the two are the same within noise (Low 8.2 → 8.3). The difference is the new story camera, which frames the racers closer, so more of the screen is covered by their glowing, see-through shapes. The automatic step-down still engages. | "Must not make it laggy again." On a real laptop GPU this is far below a frame's budget; Rob's laptop check is in the release checklist. |
| **Outpace, the story camera:** the whole track while the class votes for a deal; during the questions, beside and a little behind the class with the Hunter in view behind and room ahead to home; in the sprint, the class and the Hunter from slightly behind. With reduced motion the camera holds one wide view of the whole track in each round. | The brief. |
| **Outpace, surge, lunge and the gap:** a correct round sends a gold streak behind the class as it moves; a miss makes the Hunter lunge with a magenta streak (in the sprint, a quick jump forward and back, since the Hunter's position there is fixed by the rules); a gap meter in the panel shows home, the class, the Hunter and the steps between, with "N steps ahead of the Hunter" and "N to home" (the sprint shows steps to home). | The brief. |
| **Outpace, the wow moments:** a catch plays in slow motion (the burst runs at about a quarter speed, easing back to full) while the camera swings round it, with the soft flash; an escape bursts through the finish arch with confetti and the arch bulbs running a colour light show, and the set lights turn gold. The last ten seconds of the sprint turn the set's lights and the clock red. Space or Enter skips any of these to the result. Reduced motion: no slow motion, swing, confetti or light show, the camera stays still. Low graphics: half the confetti. | The brief. |
| **Category Clash and Hex Hunt use CSS 3D (perspective, flips, bevels and light) rather than WebGL.** Their boards stay crisp text at any size and readable from the back of the room, cost almost nothing on old classroom PCs, and keep the existing tested controls; a WebGL rebuild would have risked readability and every existing test for little visible gain. | "Readability from the back of a classroom beats spectacle", and the brief's performance rules. |
| **Category Clash:** a lit studio (three soft spotlights from above, a darker floor); bevelled 3D tiles with a lit top edge and a deep drop to the wall; a picked tile flips and the question card grows out of it while the board pushes in slightly; answered tiles flip back in the winning team's colour; a light sweeps across each winning team's score panel. **The ★ moment:** the lights dim on everything else, the tile spins twice towards the class and bursts with gold light, then its question appears (1.5 s, skippable with Space or Enter). Reduced motion: the plain change, no flips or spins. Low graphics: flat shading. | The brief. The brief's "stolen!" effect is not used: Category Clash has no steals (every correct team scores), and rules are not to change. |
| **Hex Hunt:** raised hexes (a darker side under each, a bevel highlight on the face) kept face-on; a claimed hexagon pops up with a ring of light; each half's edges glow more strongly the further its longest chain reaches across the board. **The win:** the winning chain lights up hex by hex from edge to edge while the view zooms in and sweeps along it, then confetti in the team's colours and the result (about 1.5–2 s, skippable). Reduced motion: straight to the result. | The brief. |
| **Host reactions:** a new "gasp" pose (hands up, brows raised) for when the Hunter is one step behind; he groans at a catch, cheers at escapes, star tiles and wins, and claps for claimed hexagons. He stays in his own corner or panel row in these games, so he never covers the board, track, questions or controls. | The brief. |
| **Tests:** `tests/presentation.spec.js` (Outpace set, sprint track, clock, red lights, catch skip, escape confetti and skip; Category Clash flip, winner tiles, sweep, ★ moment and skip, reduced motion; Hex Hunt 3D hexes, edge glow, chain and skip, reduced motion); the screenshot sweep can now run at High (`npm run test:screens`), Low (`test:screens:low`) and with reduced motion (`test:screens:reduced`), and checks the new Start game card, cursor hint and gap meter for overlaps. Two tests were made robust to a busy machine: the Outpace frame-rate floor and step-down wait, and the Over the Edge jackpot test, which now seeds just before Start. That last one exposed a real bug, fixed: decorative counters dropped behind the setup card could land in the real game. | The brief's test list. |

## 1.0.1: Smoother Outpace

| Decision | Reason |
|---|---|
| **No bloom (full-screen glow) pass, no point lights, Lambert instead of physically based shading, and drawing at 1:1 resolution.** The runner's and Hunter's glow and the catch and escape flashes are additive glow sprites; only an ambient and a directional light remain (both a little brighter to make up for the lost point lights). Measured per frame: JavaScript about 1.5 ms (not the problem); 5 lights and 16 shader programs before, 2 lights and 8 after. On the test machine's software renderer at 1366×768: Deal Round 8.7 → 19–21 fps, Final Sprint 15 → 29 fps. | Rob found Outpace still laggy after 1.0.0. The bloom pass (several full-screen blur passes) and three point lights lit on every pixel of every surface were the big costs on school laptops' integrated graphics; the look is almost the same. |
| **The automatic step-down starts sooner and goes further:** after a second and a half averaging over 22 ms a frame (under about 45 fps), instead of two seconds over 26 ms. Level 1 removes the floating dust, the set dressing (rigs, lamps, neon line) and the light beams; level 2 draws at three-quarter resolution. Low graphics starts at the level-1 look. | Lag that stayed just under the old threshold never triggered it. |

## Things not done

| Item | Reason |
|---|---|
| Manual playtesting on a real interactive whiteboard and in Safari. | Not possible from the build environment; recommended before release. |
| Trade-mark searches beyond a quick web search. | A formal UK IPO search for "Over the Edge" and "Outpace" in classes 9, 28 and 41 is worth doing before selling. |

**Frame-rate independent motion (after Rob's laptop test: still stuttering when the camera and racers moved, even at Low).** Low graphics did not help, so the cost was not drawing: the camera follow, the racers' spring and the sequence effects all stepped a fixed amount per frame, so speed depended on the screen's refresh rate and any uneven frame showed as a jerk. Every step is now scaled by the real frame time from the browser's own frame timestamp (`ease(k) = 1 − (1 − k)^(dt·60)` for the follows; the spring sub-stepped in quarter-frames, which gives the same path at 30, 60 and 144 Hz to three decimal places). A software WebGL renderer (SwiftShader, llvmpipe, Microsoft Basic Render) is detected at start and begins at step-down level 1.

**The sign's bulbs** changed from a gentle random twinkle (dipping to 45%) to a running marquee: a lit band runs along the top and back along the bottom in 2.8 s, lit bulbs carry a soft halo, unlit ones sit at 22%.

**Still stuttering as the camera moved (Rob's second laptop test).** A browser trace of one move found three causes. (1) Parts of the set first coming into view, and the speed streaks first appearing, were uploaded to the graphics chip mid-move, and the browser waits for that: now everything is drawn once, unhidden and unculled, inside the first frame after entering the game, after a change of look and after the sprint track is built (the real frame is drawn straight after, so it is never seen). (2) The answer shake moved the camera to a new random spot every frame for about a third of a second, baked into its glide: now a smooth sway added only for the drawn frame. (3) The camera framed the racers' live, springy positions, so it wobbled as they overshot: it now frames where they are heading (Deal Round and Final Sprint). Also: the drawing buffer is resized only when its size or resolution really changes (each resize makes the browser rebuild it and wait). Measured camera speed now rises and falls in one smooth curve through a move.

**Still jittery, yet Over the Edge (with bloom and a higher resolution) is smooth on the same laptop.** So the cause was in Outpace's motion, not drawing. Recording every frame on a steady virtual 60 Hz clock showed it: `updateViewShift` (which keeps the race clear of the HUD panels) ran every sixth frame and moved the picture a quarter of the way each time, so whenever the question panel changed size the whole picture stepped 2–4 px at 10 Hz. Now the layout is measured every sixth frame but the picture slides there every frame with a critically damped follow (0.3 s). The camera follow uses the same critically damped follow (0.45 s), so it eases in instead of starting at full speed; the racers' spring is damped more (0.72 per frame, from 0.82) so the class no longer slides backwards on screen as it lands; tags are placed to a tenth of a pixel. A new test steps a move on the virtual clock and fails if the picture jumps more than 2.5 px in a frame or the camera's speed changes abruptly.


## Question banks (QUESTION-BANKS-BRIEF), first run

**One plain-text file per specification topic, checked by a tool.** Packs live in
`packs/<board>/<subject>/<ref>-<topic>.txt` in an extension of the teachers' own format (Q, A,
Accept, Ref, D, HT, RP, Calc, Note, Id). Plain text keeps every question readable and reviewable
by Rob in a text editor and in diffs; `tools/packs.js` parses it, checks it and turns it into
compact data for the single HTML file. The subtopic is derived from the Ref (its three-level
heading) and hexOk from the shared Hex Hunt letter rule, so neither can be mistyped.

**Specification registries, not the PDFs, in the repository.** Each specification's numbered
points, heading titles, Higher-tier-only headings and required practicals are extracted to
`packs/specs/<board>-<code>.json`. The checker uses them to reject any Ref that is not a real
point, any question on an HT-only heading that is not tagged Higher, missing coverage of a point
or a required practical. The PDFs are copyrighted and are not committed. A second scan found
three headings whose "(HT only)"/"(chemistry only)" label sat on the next line (Chemistry 4.3.4,
4.3.5, 4.2.4, 4.8.3; Physics 4.4.3); the extractor now reads those too.

**Version used.** The brief asks for the current published specification. AQA's specification
pages give Biology 8461 version 1.0 (21 April 2016), Chemistry 8462 version 1.1 (4 October 2019)
and Physics 8463 version 1.1 (30 September 2019); these are what the packs follow and what the
Question bank shows.

**"Key ideas" (AQA 4.8, 4.11, 4.9) has no pack.** It lists cross-cutting ideas examined through
the other topics, not content of its own.

**How many questions.** At least max(30, 3 × the number of lowest-level specification points)
per topic, so larger topics get proportionally more, with every point asked about at least
twice (three in practice) and every required practical at least twice (three in practice).
Writers aimed about 15% above target so checking could remove weak questions without a shortfall;
in practice checkers rewrote far more than they removed.

**Writing and checking are separate.** Each topic was written by one agent from that topic's
specification text alone, then checked by a different agent that read every question against the
specification and then again only to hunt errors (re-doing every calculation independently).
Writers listed their own doubts; checkers had to resolve each one. Across the 25 AQA science
packs the checkers rewrote 185 questions, added 34 and removed 6, and settled every doubt,
so QUESTIONS-TO-CHECK.md has no open items for the AQA sciences.

**"Tier" now means Foundation/Higher, "difficulty" means 1-3.** The brief uses tier for the exam
tier, so the 1-3 scale (called tiers in the overnight brief) is now difficulty everywhere: in the
data (`difficulty`), the help text and the guide. Teachers' text: `Difficulty: 1-3` sets it;
`Tier: 1-3` lines from 1.0.x sets still read as difficulty; `Tier: Higher` marks Higher-tier-only
questions; `Level: 1-5` from the first games still maps 1-2/3/4-5. A pasted `Difficulty: 4` or `5`
(the old 1-5 scale under that name) reads as 3. Sets already saved keep their difficulty (saved
values are migrated when loaded).

**Higher tier is not automatically difficulty 3.** The overnight definition counted
Higher-tier-only content as difficulty 3. With a Foundation/Higher switch now separate, a
one-word recall of Higher content is difficulty 1; checkers re-judged such questions, so each
subtopic has a spread at every difficulty and Category Clash rows stay honest.

**Higher tier filter.** "Include Higher tier only questions" in the question pack dropdown
(default on, remembered). Off, every game leaves out questions tagged Higher.

**Subjects and boards.** The subject list is exactly Biology, Chemistry, Physics, Maths, History,
Geography, plus Other for teachers' own sets. Boards are AQA and Edexcel only (the brief's scope).
Teachers' sets filed under Combined Science or English (subjects that no longer exist) are left
exactly as saved and show under Other; a saved subject of Combined Science opens on Biology.

**The question pack dropdown.** One control on the main screen: "Mixed: all topics" (per
specification, so Edexcel Geography A and B will each have one), then the topics in specification
order, then the teacher's own sets, all tickable together; and the Higher tier switch. The choice
is remembered for each subject and board. Every game reads it as one combined set.

**Category Clash with one topic.** When exactly one built-in topic is ticked, its specification
subtopics (three-level headings) are the columns. Every AQA science topic has at least two
subtopics; Biology 4.4 Bioenergetics, Chemistry 4.5 Energy changes and 4.6 The rate and extent of chemical change, and Physics 4.8 Space physics have only two, so the
board shows two columns for those single-topic lessons (choosing two topics gives the usual
board). Subtopics with no question at some difficulty borrow from the nearest, as before.

**Accepted answers and notes are shown.** Every game shows "Also accept: …" and the teacher's
note in smaller type under the answer, for built-in and teachers' own questions.

**Size.** With the 1,425 AQA science questions the file is about 1.45 MB (from 1.18 MB). The full
scope may reach roughly 6 MB; the packs are already compact arrays, and if size becomes a
problem they will be compressed inside the single file, as the brief allows.

**Pearson Edexcel specifications (workaround).** qualifications.pearson.com resets every
connection from the build environment. The specifications were therefore taken from the Internet
Archive's copies of Pearson's own PDFs, at the same qualifications.pearson.com addresses, captured
in September 2026 (each registry's `sourceNote` gives the capture date). These are Pearson's
published files, unchanged; the issue number and date printed in each are recorded. Rob should
confirm on Pearson's site that each issue is still current (listed in QUESTIONS-TO-CHECK.md).

**Edexcel subtopics.** Edexcel science specifications number points (1.1, 1.2, …, with B/C/P for
separate-science-only points) but have no subtopic headings. For Category Clash columns the points
of each topic are grouped into 2–5 subtopics in specification order (e.g. "Cells and microscopy",
"Enzyme action"); the groups are app labels only, held in the registry's `parents` map, and every
question's Ref is still the specification's own point number.

**Edexcel Higher tier.** Pearson prints Higher-tier-only content in bold. Bold was read from the
PDF's font information: whole points in bold are Higher only; where only part of a point is bold,
only questions on that part are tagged Higher.

**AQA Maths.** Version 1.1 (September 2026) is used. Its content is in three columns (Basic
foundation, Additional foundation, Higher only); the third column is Higher tier only. Ratio,
Probability and Statistics have no subheadings, so their points are grouped for Category Clash
(Ratio: units and fractions; ratio and percentages; proportion; rates and growth. Probability:
experiments; combined events. Statistics: samples and charts; averages and correlation).

**Compressed question data.** The built-in packs are stored inside the single file
DEFLATE-compressed and base64-encoded, one string per topic (about 40% of the plain size), and a
small built-in decoder (src/shared/inflate.js, no network, no libraries) unpacks a topic the first
time it is used. With every board and subject the file would otherwise grow by about 1.5 MB of
question text; compressed it grows by about 0.6 MB, so it opens faster from school network drives
and email. Unpacking a topic takes about a millisecond.

**Later packs written with a faster model, in a workflow.** To keep within the usage allowance, the Edexcel
Physics 10–15, all History and all Geography packs were written and then independently checked by agents
on a faster model, run as one workflow (one writer and one separate checker per pack), with the same rules,
the same automated checks and the same reporting. Every pack still had its own checking pass.

**Geography case studies.** Where a specification leaves the named example or case study to the school,
the packs use widely taught examples (listed in QUESTIONS-TO-CHECK.md) so teachers can skip them if they
teach different ones.

**Geography A and B ids.** Edexcel Geography A and B share topic numbers, so their question ids include the
specification code (edexcel-geog-1ga0-8-001), keeping every id unique.

## Small fixes (1.2.1)

**Maths answer times: 45 sec, 1 min 30, 2 min (default 1 min 30), not 1, 2 and 3 minutes.** The Maths
packs are short single-answer questions: about a third are recall (difficulty 1, a few seconds), and the
hardest (difficulty 3, about a quarter) take two or three lines of working on a mini whiteboard, which
fits comfortably in 2 minutes. Three minutes would leave most of the class waiting on most questions and
push a 10-minute game past half an hour; 45 seconds suits a quick-fire recap. Space still ends any
countdown as soon as the boards are ready. The choice is one shared setting (remembered) shown on every
setup card only when Maths is the subject.

**Outpace's Final Sprint with Maths** keeps the same rules and target but lasts longer in step with the
answer time (60 seconds for each 20 seconds of answer time: 2 min 15, 4 min 30 or 6 min), so a class still
gets through the 3 or 4 questions the target is tuned for.

**Outpace step-counter strip removed.** Everything it showed is still on screen: the gap and the distance
home are on the 3D track in the Deal Rounds and in words in the status line under the deal ("N steps to
home · Hunter N steps behind"); in the Final Sprint the target line ("N of M steps") shows progress.

**Full screen** uses the browser's own full-screen mode on the whole page (it works from a double-clicked
file). Browsers normally keep the Esc that leaves full screen to themselves; where one passes it on to the
page, Showtime takes that Esc (and a second one within a quarter of a second) as leaving full screen only,
so it never also opens the Menu. The F key does nothing while typing in a text box.

**Hex Hunt claim timing.** While the question card is open, the hexagon being played is drawn as it was;
its new colour, pop and burst appear when the teacher goes back to the board. When that hexagon joins a
half's edges it pops first, and the winning chain lights up just after (0.6 s later).

## Playtest fixes (1.3.0)

**Countdown at zero waits for the teacher.** Instead of starting "show me" by itself, the countdown stops at
zero with "Time's up! Press Space when ready". The +10 s key (T) works while counting and after time is up.

**Pause** is one shared module (CGB.pause): a game clock that stops while paused, a pausable timeout for game
events, and a hold that prompts and dialogs take while open (so "Leave this game?" and Settings pause a game
in progress without the banner). While paused by the teacher every game key waits except P, F and Esc, and
on-screen CSS animations are frozen. Over the Edge's physics, Outpace's sequences and sprint clock, the "3, 2, 1"
and Hex Hunt's and Category Clash's big moments all run on the game clock.

**End game and show results** sits at the end of every game's top bar (tap twice, like Delete) and in the
Menu prompt. Category Clash's own End game button is replaced by it; the top bar is above the question panel,
so it works while a question is open. Hex Hunt ended early: the half with more rounds wins, then more
hexagons in the round in play; otherwise a draw. Outpace ended early shows the points banked so far.

**Double presses.** Category Clash and Hex Hunt ignore Enter (and a keyboard "click" on a focused tile) for half a
second after returning to the board. A Space within half a second of the last one is a repeat while the
countdown or the "3, 2, 1" is running. Results screens ignore all keys for 2 seconds. The browser's own "Leave
this page?" shows when the page is closed or refreshed while a game is in progress.

**Outpace Final Sprint: 90 seconds and new targets.** At classroom pace a sprint question takes about 30 to 33
seconds (playtest), so 90 seconds fits about 3 questions. Targets were tuned by simulation (question time 26 to
38 seconds, teams spread around the class mean, a shared "tricky question" factor, no new question in the last
10 seconds, the question on screen always counted): for 2 to 6 teams on a Standard deal, 4, 6, 7, 9 and 11 steps.
An average class (about 60% of boards right) then wins 48 to 65% of the time, and a class getting most answers
right (85%) 92 to 98%. Cautious takes a step off and Bold adds one. With Maths the sprint is 90 seconds plus 3 times
the extra answer time (2 min 45, 5 min, 6 min 30), so it still fits about 3 questions.

**Outpace final question.** When the clock passes 10 seconds the question on screen becomes the "Final question!":
it is answered, marked and counted even if the clock reaches zero meanwhile, and then the sprint ends; no new
question starts in the last 10 seconds.

**Deal Round: more than half.** The runner steps forward only when more than half the teams are right (with 2
teams, both); half or fewer and the Hunter gains a step.

**Hex Hunt best of three.** Same 4 × 4 board and rules each round; the half that did not take the last round picks
first in the next. With Maths, one round. "No hexagon won after about 12 questions" is read as 12 questions in a
row with no hexagon won (so a round can't run on for ever even after some hexagons are taken): the round then
goes to the half with more hexagons, or to neither if level. A match has at most three rounds; level rounds at
the end make a draw.

**Calculations: 45 seconds.** The existing Calc field now means "needs a calculation". Every Physics and Chemistry
question was screened (419 candidates with numbers in the question and the answer, or "calculate"), and each
candidate was read: 347 were tagged (one-step recall such as "a 40 W lamp transfers how much energy each second",
rounding, significant figures, balancing equations and electron counts by rule were not). Maths keeps its own
answer time.

**Maths game lengths** are estimates from the playtest timings (per question: the answer time plus about 15 to 25
seconds for reading, show me, marking and moving on), shown on the Answer time choice and in the guide.

**Over the Edge light mode.** On a machine with no graphics chip (software drawing) the game ran at 3.7 frames a
second at 1366 × 768, whatever the Graphics setting: 557 draw calls in standard materials at full resolution.
Measured there: half resolution alone 8.5 fps; simple materials alone 11.9; both 17.8. The light mode uses half
resolution, matte (Lambert) materials, no shadows and no glow: 16.9 fps. It switches on at once when the browser
reports software drawing, or after 4 seconds of play under 20 frames a second, with a short note on screen. The
physics may also take up to 15 steps a frame in light mode, so it keeps real time even at low frame rates.

**Top bar.** Menu, Sound, Pause, Full screen, Settings and End game; the buttons are a little more compact, and
Category Clash's and Hex Hunt's headings start further right to clear it.

## Combined Science and separate sciences (1.4.0)

**Specifications used** (fetched October 2026): AQA Combined Science: Trilogy 8464 version 1.1 (4 October 2019); Pearson Edexcel Combined Science 1SC0 Issue 6 (March 2024); compared with AQA 8461 1.0, 8462 1.1, 8463 1.1 and Pearson Edexcel 1BI0, 1CH0, 1PH0 Issue 4 (March 2024). Synergy (8465) is not included.

- **Edexcel:** Pearson uses the same statement numbers in 1SC0 as in the separate sciences, and marks separate-only statements with a B, C or P suffix (whole topics: Chemistry 5 and 9, Physics 7 and 11). Every unsuffixed statement was found in the 1SC0 PDF, and no suffixed one. Higher tier (bold) was compared between the PDFs statement by statement: the same in both. So the Combined Science reference of an Edexcel question is its own reference.
- **AQA:** Trilogy renumbers (Biology 4.x, Chemistry 5.x, Physics 6.x), so each separate-science heading was matched to its Trilogy heading by title, not by number. Points under a "(biology/chemistry/physics only)" heading are separate only. Three needed a hand match: 8461 4.5.2.1 → 4.5.2 (no subheading in Trilogy), 4.5.3.7 Negative feedback → 4.5.3.6 Feedback systems, 8463 4.5.6.3.4 → 6.5.4.3.4. "(HT only)" content inside each shared point was counted in both specifications: identical, so no point's tier differs between the courses.
- **Partly separate-only points (AQA Physics):** 4.1.2.1 (required practical 2, thermal insulation, is physics only) and 4.5.7.2 (momentum calculations on events are physics only). The 14 questions on them were read and tagged one by one with "Sep: yes/no" (6 separate only). The pack checker now requires that tag on such points.
- **Tags live in code, not in every question:** tools/spec-map/*.json holds the point-by-point map; tools/packs.js gives each question sepOnly, combRef and combTier from its Ref. The Combined Science packs in the app are views of the same packs.
- **Checking pass on tiers:** every question on a point that mixes Foundation and Higher content (163 in the sciences, 140 in Maths) was read against the Higher-only text. Changes: Edexcel 13.10 (transformer power equation) is not bold in either specification, so its 3 questions lost "Higher"; Edexcel 6.27 "net decline as a ratio" is bold in both, so 3 questions became Higher; 2 Maths questions using surds became Higher. "Limiting factor" (one factor) and "creates an oxygen debt" stay Foundation: both are in AQA's Foundation text.
- **Too few questions after filtering:** below 30 in Combined Science were AQA 5.7 (22), 5.8 (28), 5.10 (27), 6.7 (28) and Edexcel Physics 9 (25), 13 (20), 15 (23); with Higher left out, AQA Chemistry 5.3/4.3, Edexcel Physics 4, 9 and 13 had fewer than 16 letter answers for a Hex Hunt board. 80 new questions fix all of these. The test now requires, for every topic and "Mixed", both boards, both courses, with and without Higher: at least 20 questions and 16 letter answers, and a full Category Clash board.
- **Category Clash:** with one topic chosen, a subtopic with fewer than three questions borrows from the nearest subtopics of the same topic, so no tile is empty.
- **Course control:** its own row under the exam board (two selects on one row were too narrow at 1366 × 768). Selections are remembered separately for each course.
- **Higher tier checkbox:** hidden for History and Geography, which are not tiered; an unticked box carried over from another subject leaves nothing out there.

### Question counts for Combined Science

| Board | Combined Science topic | Questions | Without Higher | Separate-science pack |
|---|---|---|---|---|
| AQA 8464 | 4.1 Cell biology | 40 | 40 | 4.1 (47) |
| AQA 8464 | 4.2 Organisation | 42 | 42 | 4.2 (42) |
| AQA 8464 | 4.3 Infection and response | 34 | 34 | 4.3 (50) |
| AQA 8464 | 4.4 Bioenergetics | 39 | 32 | 4.4 (39) |
| AQA 8464 | 4.5 Homeostasis and response | 36 | 27 | 4.5 (68) |
| AQA 8464 | 4.6 Inheritance, variation and evolution | 60 | 56 | 4.6 (84) |
| AQA 8464 | 4.7 Ecology | 44 | 44 | 4.7 (80) |
| AQA 8464 | 5.1 Atomic structure and the periodic table | 49 | 48 | 4.1 (56) |
| AQA 8464 | 5.2 Bonding, structure, and the properties of matter | 78 | 76 | 4.2 (89) |
| AQA 8464 | 5.3 Quantitative chemistry | 44 | 29 | 4.3 (60) |
| AQA 8464 | 5.4 Chemical changes | 51 | 40 | 4.4 (55) |
| AQA 8464 | 5.5 Energy changes | 32 | 25 | 4.5 (46) |
| AQA 8464 | 5.6 The rate and extent of chemical change | 46 | 32 | 4.6 (46) |
| AQA 8464 | 5.7 Organic chemistry | 36 | 36 | 4.7 (74) |
| AQA 8464 | 5.8 Chemical analysis | 34 | 34 | 4.8 (67) |
| AQA 8464 | 5.9 Chemistry of the atmosphere | 46 | 46 | 4.9 (46) |
| AQA 8464 | 5.10 Using resources | 33 | 29 | 4.10 (53) |
| AQA 8464 | 6.1 Energy | 58 | 56 | 4.1 (63) |
| AQA 8464 | 6.2 Electricity | 44 | 44 | 4.2 (51) |
| AQA 8464 | 6.3 Particle model of matter | 33 | 33 | 4.3 (42) |
| AQA 8464 | 6.4 Atomic structure | 31 | 30 | 4.4 (49) |
| AQA 8464 | 6.5 Forces | 83 | 70 | 4.5 (102) |
| AQA 8464 | 6.6 Waves | 32 | 28 | 4.6 (58) |
| AQA 8464 | 6.7 Magnetism and electromagnetism | 34 | 26 | 4.7 (54) |
| Edexcel 1SC0 | 1 Key concepts in biology | 55 | 53 | 1 (64) |
| Edexcel 1SC0 | 2 Cells and control | 37 | 37 | 2 (62) |
| Edexcel 1SC0 | 3 Genetics | 50 | 50 | 3 (83) |
| Edexcel 1SC0 | 4 Natural selection and genetic modification | 34 | 29 | 4 (52) |
| Edexcel 1SC0 | 5 Health, disease and the development of medicines | 58 | 58 | 5 (90) |
| Edexcel 1SC0 | 6 Plant structures and their functions | 40 | 34 | 6 (55) |
| Edexcel 1SC0 | 7 Animal coordination, control and homeostasis | 46 | 29 | 7 (76) |
| Edexcel 1SC0 | 8 Exchange and transport in animals | 40 | 40 | 8 (47) |
| Edexcel 1SC0 | 9 Ecosystems and material cycles | 44 | 44 | 9 (68) |
| Edexcel 1SC0 | 1 Key concepts in chemistry | 184 | 164 | 1 (184) |
| Edexcel 1SC0 | 2 States of matter and mixtures | 43 | 43 | 2 (43) |
| Edexcel 1SC0 | 3 Chemical changes | 108 | 87 | 3 (108) |
| Edexcel 1SC0 | 4 Extracting metals and equilibria | 59 | 48 | 4 (59) |
| Edexcel 1SC0 | 6 Groups in the periodic table | 56 | 52 | 6 (56) |
| Edexcel 1SC0 | 7 Rates of reaction and energy changes | 62 | 58 | 7 (62) |
| Edexcel 1SC0 | 8 Fuels and Earth science | 97 | 97 | 8 (97) |
| Edexcel 1SC0 | 1 Key concepts of physics | 38 | 38 | 1 (38) |
| Edexcel 1SC0 | 2 Motion and forces | 108 | 85 | 2 (115) |
| Edexcel 1SC0 | 3 Conservation of energy | 48 | 45 | 3 (48) |
| Edexcel 1SC0 | 4 Waves | 40 | 35 | 4 (64) |
| Edexcel 1SC0 | 5 Light and the electromagnetic spectrum | 46 | 36 | 5 (83) |
| Edexcel 1SC0 | 6 Radioactivity | 104 | 98 | 6 (157) |
| Edexcel 1SC0 | 8 Energy – forces doing work | 53 | 53 | 8 (53) |
| Edexcel 1SC0 | 9 Forces and their effects | 35 | 20 | 9 (50) |
| Edexcel 1SC0 | 10 Electricity and circuits | 143 | 139 | 10 (143) |
| Edexcel 1SC0 | 12 Magnetism and the motor effect | 44 | 29 | 12 (48) |
| Edexcel 1SC0 | 13 Electromagnetic induction | 37 | 22 | 13 (55) |
| Edexcel 1SC0 | 14 Particle model | 53 | 53 | 14 (69) |
| Edexcel 1SC0 | 15 Forces and matter | 33 | 33 | 15 (68) |

Totals (Combined Science / without Higher / separate science): AQA biology 295 / 275 / 410; AQA chemistry 449 / 395 / 592; AQA physics 315 / 287 / 419; Edexcel biology 404 / 374 / 597; Edexcel chemistry 609 / 549 / 609; Edexcel physics 782 / 686 / 991.

Whole topics that are separate science only: AQA 8463 4.8 Space physics (44); Edexcel 1CH0 5 Separate chemistry 1 (97); Edexcel 1CH0 9 Separate chemistry 2 (139); Edexcel 1PH0 7 Astronomy (67); Edexcel 1PH0 11 Static electricity (34).

## Editions for sale (1.5.0)

- **One source, nine files:** tools/editions.js lists the editions; build.js builds each with only its packs and `CGB.EDITION` (name and subjects). Nothing else in the code differs, so a fix made once is in every product. The main product file (dist/showtime-classroom-gameshows.html) is the Mega bundle, so every existing test and the screenshot sweep cover it.
- **Free taster topics** (one per subject, both boards where they share it): Biology: AQA 4.1 Cell biology and Edexcel 1 Key concepts in biology (cells, microscopy, enzymes). Chemistry: AQA 4.1 Atomic structure and the periodic table and Edexcel 1 Key concepts in chemistry. Physics: AQA 4.1 Energy and Edexcel 3 Conservation of energy. Maths: Probability (AQA 3.5, Edexcel 5). History: Germany, the most taught option on both boards (AQA 1AB Germany 1890–1945, Edexcel 31 Weimar and Nazi Germany 1918–39). Geography: hazards (AQA 3.1.1 The challenge of natural hazards, Edexcel A 2 Weather hazards and climate change, Edexcel B 1 Hazardous Earth). The Combined Science versions of the science topics come with them.
- **One-subject editions** show the subject as a label rather than a one-item dropdown, with a small "Own sets" button for Other (the teacher's own sets), since the brief asks for both a label and Other in every edition.
- **Saved data:** all editions share the browser storage of files opened from disk, so own sets, history, host and settings carry over on upgrade. The saved subject is only written when the teacher changes it: an edition that does not have the saved subject opens on its own first subject without saving, so opening the Biology edition never moves the Mega bundle off History. Pack selections are kept per subject, board and course; one naming a pack the edition lacks falls back to "Mixed: all topics" without being overwritten. Sets saved under a subject the edition lacks show under Other, unchanged.
- **Speed:** the question data was already compressed (DEFLATE, unpacked per pack on first use), so the Mega bundle (1.9 MB) shows its launcher in well under a second; no lazy loading was needed. Times are in dist/editions/README.md.
- **Tests:** every edition is opened offline (no errors, no requests, right subjects, exactly its own packs, taster topics, About text). Full games of all four games are played in the Free taster (smallest) and the Mega bundle (largest) only: every edition runs the same game code with different packs, and every pack is already checked for enough questions for each game. Agreed with Rob to save test time.
- **Listing images:** every edition gets its own cover (edition name, its question count). Game and question bank pictures are made in the edition's subject for each one-subject edition and the taster; the Science mega pack reuses Chemistry's and the Mega bundle Biology's (tools/make-listing.js --reuse).

- **Free taster images:** the cover and game screenshots for the taster are left to Rob (screenshots taken by hand); `dist/listings/free-taster/` has the listing text and the images that were made automatically.

## Fixes from classroom use (1.5.1)

- **Space confirms marking:** Space now does what Enter does in the marking step; the half-second Space guard now covers it, so the Space that skips "3, 2, 1" cannot also confirm an empty marking.
- **Lost Deal Round:** in testing the Final Sprint already followed a lost Deal Round, but nothing said so and a class could not choose. The "Caught!" card now says the class can still play the Final Sprint, with that as the default button and "End the game here" as the other choice. If the game still ends on its own, please tell me exactly what was on screen.
- **Escape camera:** two causes: while the tether strained the camera moved without turning, and the dash home (0.6 s) left the picture before the camera arrived. The camera now frames the racers, weighted toward the runner, and follows the dash, which takes about 1.25 s.
- **Esc and full screen:** the browser's Keyboard Lock API (Chrome and Edge) hands Esc to the page in full screen, so Esc is the game's Menu key and only F leaves full screen. Browsers without it (Firefox, Safari) always leave full screen on Esc: that cannot be prevented, so there that Esc is not also passed to the game.
- **Leave prompt:** Esc again confirms leaving; key repeat from a held Esc is ignored. "Keep playing" still closes it.
- **Hex Hunt top bar:** a vertical stack down the left while playing (setup and results keep the horizontal bar).
- **Change topic:** the same dropdown as the main screen, anchored under "Change". With no questions at all (a subject with no packs) it still goes to the main screen, since the subject must change there.


## No answer countdown (1.5.3)

- Rob found the countdown did not work well in real games, so the think phase has no timer: the question waits for Space. Everything that existed only for the timer was removed (Time's up, +10 s and T, the calculation 45 s label, the Maths Answer time choice). `Calc: yes` in a question set is still accepted and ignored, so existing packs and teachers' own sets keep loading.
- The Final Sprint is a game clock, not an answer timer, so it stays. Its length used to grow with the Maths answer time (5 minutes at the default); Maths now has a fixed 5-minute sprint and every other subject 90 seconds.
- Pause now only stops the game clock, the sprint clock and the big moments; the pause test checks the game clock instead of a countdown.

## Classroom feedback (1.6.0)

- **Start game gate:** removed from Over the Edge, Outpace's Deal Round, Category Clash and Hex Hunt. The only gate left is Outpace's Final Sprint ("Start the Final Sprint", Enter). The test-only bypass for gates is gone too, so the sprint waits in every test and in every subject.
- **Over the Edge landing:** the prototype's `upperLanding` had a 25% chance of landing on top of a nearby counter even with space free. Now: nearest free gap to where the counter leaves the pegs (searching up to four counter radii each way, nearest first), and only if none, on top of the nearest counter. The landing is also recomputed every frame while the counter is in flight (the shelf moves), so it never arrives at a spot that has since been filled. The new test calls the landing 3 times at 160 moments of the shelf's movement and 18 positions each: the answer never varies, and a free gap is never ignored.
- **Over the Edge question:** the big question box (added in 1.3.0) is removed again, as asked; the right-hand panel shows it once.
- **Why Hex Hunt repeated questions:** (1) `buildDeck()` shuffled the whole usable pool again for every new board and kept no record of what had been asked, so a second round or game could ask the same questions; (2) only questions whose answer starts with a letter (`hexOk`) can go on the board, which is about 57% of a topic, so a single topic's usable pool was often 20 to 40, fewer than the 48 hexagons a best-of-three needs. Fixes: what has been asked is remembered per subject, board and course (up to 1,500 questions, in `hh.recent`); each board is dealt unasked questions first, then unasked questions from the subject's other topics (only when the chosen topic has fewer than 48 usable), then asked ones, longest ago first. The test plays two full matches in a row on one topic and allows at most 10% repeats.
- **Hex Hunt pool sizes** (usable questions per topic pack, before this job): AQA biology: 28 to 60 (median 36); AQA chemistry: 31 to 64 (median 39); AQA geography: 28 to 50 (median 34); AQA history: 22 to 45 (median 36); AQA maths: 21 to 40 (median 30); AQA physics: 21 to 63 (median 36); Edexcel biology: 30 to 75 (median 43); Edexcel chemistry: 30 to 90 (median 51); Edexcel geography: 30 to 49 (median 37); Edexcel history: 30 to 63 (median 38); Edexcel maths: 18 to 39 (median 28); Edexcel physics: 20 to 111 (median 37). 18 packs had fewer than 30 (AQA Biology 4.1 28; AQA Geography 3.2.3.2 28; AQA History 1AA 22, 1BD 27, 1BE 29, 2BA 28; AQA Maths 3.1 26, 3.3 24, 3.5 21; AQA Physics 4.3 21; Edexcel Maths 1 24, 3 26, 5 18, 6 28; Edexcel Physics 1 20, 3 26, 8 22, 11 26). The 145 new questions bring each of those to 30 or more (smallest pack now 30, 135 packs, about 5,550 usable in all). Maths and Physics are the thinnest because many answers there are numbers or symbols, which have no first letter. Foundation-only and Combined Science views of a pack can still be under 30; the widening above covers those, so no more questions were needed for them.
- **Top bar and cards:** the earlier vertical top bar for Hex Hunt is reverted. The bar stays across the top in every game; each game gets `--topbar-h` (set from the bar's real height, so a bar that wraps on a narrow screen is allowed for) and its question cards, setup screens and results start below it. Tests check Hex Hunt, Category Clash and Outpace at 640×800, 960×600, 1366×768 and 1920×1080.

- **Test changes after the last full run (1.6.0).** The Final Sprint tests now press Enter on "Start the Final Sprint", as a teacher would. The Hex Hunt side-buttons test was removed (the top bar stays across the top; `feedback.spec.js` covers it). While a question is up, Hex Hunt hides the keyboard-cursor hint and the card sits below the larger turn line, so nothing overlaps at 1366×768. The jackpot test starts the jackpot nearer the edge (0.02), because counters now land flat and settle deterministically, so fewer land on top and shove it. The "dropping first" fairness test uses 24 games (about 140 questions): at 9 games the result was noise (+20% on one seed), and at 24 games the first dropper's edge is 0%.

## Home screen music (draft stage)
- Composed in code (`tools/music/loop.py`, MIDI sources in `tools/music/midi/`), rendered with FluidSynth and FluidR3_GM. The video theme was a one-off score, so the launcher loop is a new original hook in C major (8-bar hook, 8-bar brass answer, 8-bar harmonised hook), 24 bars long: A 118 bpm 48.8 s, B 112 bpm 51.4 s, C 115 bpm 50.1 s. The loop is rendered three times and the middle pass is cut at bar lines, so reverb tails wrap round the join (checked: no step at the join larger than the music's own). Mastered quietly (peaks about 0.7 to 0.9) for classroom use. Drafts are in `music-drafts/`; waiting for Rob to choose before embedding.

## Home screen music (built in, 1.7.0)
- Rob chose draft B for both the loop and the fanfare. Embedded as MP3 (96 kbps joint stereo, about 0.6 MB, 0.8 MB as base64) via `src/shared/music-data.js`, generated by `tools/music/make-assets.py`; played by `src/shared/music.js` with Web Audio (`loopStart` 0, `loopEnd` the buffer length). MP3 was chosen over Opus because every browser decodes it; the LAME header makes decoders trim the encoder delay, and a test checks that the decoded length matches 24 bars at 112 bpm to within 10 ms, so the loop is gapless.
- The fanfare belongs to the music: it plays only if Sound and Music are both on. Music level 0.2 (fade-in 1.6 s, fade-out 1 s); the fanfare 0.42. A game opened directly from its link never plays music. Hidden tab: muted at once and the audio context suspended.
- The Music setting lives with the others (`music`, default on), so it also appears in the in-game Settings; the Sound hint now says Off silences the music too.
- Listing screenshots of the launcher were not regenerated: you said you would take those yourself.

## Science question review decisions (1.7.2)
Rob asked for every flag to be settled by judgement, and for Hex Hunt letter flags to be left alone (the letter is a hint for one correct answer; other correct answers are fine). So:
- Hex Hunt letter flags (about 720): no change.
- Wrong: course tags set to Separate only (Sep: yes); wrong Edexcel references corrected; the kelvin question removed; one 8.5 friction question removed (its content belongs to topic 9).
- Doubtful: ethene (AQA 4.7-071), Combined homeostasis (Edexcel 7-029) and iron v steel cores (AQA 4.7-054) tagged Separate only; the filament-lamp reasoning rewritten as the resistor practical; the 10 N at 30° components question removed; gas particles moving in straight lines (AQA 4.3-051) kept (sound kinetic theory a teacher would accept).
- Minor: duplicates removed (the later copy kept the earlier one); calc tags added; accepted answers tidied; Edexcel 9.4/9.5 Higher-only tags kept, since they follow the bold statements their references point to.
- Removing duplicates left eight packs just under 30 Hex Hunt-ready questions, so 17 short-answer questions were added (on-spec, checked by tools/packs.js).

## Hex Hunt number answers (1.8.0)
- Rob's idea: a number answer's letter is the first letter of the number said in words. "Zero", not "nought", for 0 (and 0.x), as the default; one word table in `src/shared/hexletter.js` if Rob prefers "nought". Fractions are said "one half", "three quarters"; standard form by its first number; money and units do not change the letter (£15 "fifteen"). Not for History or Geography, where a number is usually a year and years are said differently ("ten sixty-six").

## Reels (marketing/reels)
- The recording tools never change the game: the reel camera wraps the page's WebGL renderer (set before the game's scripts load) and moves the camera just before each frame is drawn; panels are hidden with CSS; confetti and the "+£5,000" for the jackpot reel are a recording-only overlay drawn on the same clock.
- Takes replay exactly: Math.random and the game's random source are seeded, the page clock is Playwright's fake clock (paused, moved only by the script) and Over the Edge's physics steps once per frame through its test-only manual clock. Search and render share the same code path; renders log where counters fall so a replay can be checked against its search.
- Music: the Showtime theme is the launcher loop Rob chose (draft B), so the reels and the app sound the same. Reel 3 has no music by design (brief), so its two files are identical.
- Rendered on software 3D (about 2–3 s a frame at 1080×1920); the whole set takes about 2 hours with `build.sh`. Videos are plain git files (each under 9 MB), so Git LFS was not needed.

## Demo videos for the Tes listing (marketing/video)
- Recorded from the Science mega pack's test build (the shipped edition plus the test-only hooks the takes need: the manual physics clock and the sprint and final shortcuts); nothing else differs on screen. Game code is unchanged; the recorder hides only the top bar's buttons, as in full screen.
- The 16:9 recorder reuses the reels' one (`tools/video/reels/reel.js`): seeded randomness, Playwright's paused clock moved 1/60 s per frame, the renderer trap for camera moves, and recorded sounds rebuilt offline. CSS animations and transitions run on the browser's own clock, so the recorder steps them by hand each frame as well (without this the ✓ marks and "3, 2, 1" appeared at full size in one frame).
- The games no longer have an answer countdown (removed in the class-mode feedback round), so the "every student answers" shot shows the question and then "3, 2, 1, show me!".
- Team names are Electrons, Neutrons, Protons, Photons, Ions and Atoms (the brief's "Team Electrons" style is cut off on Over the Edge's panels).
- Category Clash: the ★ tile is placed when the board is made, so a first pass finds it and the take picks it first on a fresh board.
- The board games and the launcher look best whole, so Category Clash and Hex Hunt are framed on the brand background with their logo above, rather than covered by a caption.
- Native dropdown lists never appear in a screen capture, so the launcher shot uses an on-screen pointer and real select changes.
- Music: the demo keeps its own 120 bpm score (`tools/video/music.py`, written for this edit's cues); the 15 s and 18 s cuts reuse its intro, hook and fanfare. Fixed: sections that were not whole bars ended early, leaving three short silences (36, 43 and 52 s).
- Sound levels: a cascade starts a dozen oscillators on one frame, and normalising to that single peak left everything else very quiet. The effects are now levelled by their loud passages, the music by its average level, with a soft limiter. The same fix was applied to the reels, which were remixed (their pictures are unchanged).
- No `assets/music/` track was supplied; if one is added, `edit.py main` also writes `showtime-demo-60s-1080p-own-music.mp4` to compare.
- Videos are plain git files (the largest is 28.6 MB), so Git LFS was not needed.

## Free taster improvements (1.8.1)
- **Topics kept:** Cell biology and Key concepts in biology; Atomic structure and Key concepts in chemistry; Energy and Conservation of energy; Germany 1890–1945 and Weimar and Nazi Germany; natural hazards (AQA), Weather hazards (Edexcel A) and Hazardous Earth (Edexcel B). These are the first or most widely taught topics of each course and the ones teachers try first.
- **Topic swapped:** Maths, Probability to Number (both boards). Probability is a pleasant but narrower topic; Number opens every Maths course, runs across tiers and, since number letters (1.8.0), has 62 (AQA) and 58 (Edexcel) Hex Hunt questions.
- **Thresholds** (`tools/audit-taster.js`): Over the Edge needs 10 questions, Category Clash 12 tiles (at least 4 at each difficulty, so every row has a choice), Hex Hunt about 30 with `hexOk`, and Outpace, the hungriest, a deal round (8) plus a 90-second sprint (about 25), so at least 35 questions per topic. Every view passes. Thinnest: Edexcel Geography Hazardous Earth (38 questions, 31 Hex Hunt); it is kept because it matches the AQA natural hazards topic, and flagged for Rob. Nothing was widened and no questions were written.
- **Upgrade line:** "over 1,000 questions each" would be untrue (Maths has 868), so the line says "over 800", computed from the real packs at build time (the smallest subject, both boards, rounded down to the hundred). It is part of the results text only (REVIEW_NOTE; Outpace's own results card), so it cannot appear mid-game, and only when the edition is the taster. No links; "Tes" in words only.
- **Licence line** added to every edition's About panel rather than the taster's alone: it is the same licence everywhere.
- Edition builds are all rebuilt together (one build command), but only the taster's content, About text and results changed.

## Free taster: no own questions (1.8.2)
- **Removed at build time, not hidden:** `tools/editions.js` gives the taster `own: false`; `build.js` then cuts everything between `<!-- @own -->` and `<!-- @/own -->` in `src/index.html` (the Question bank button and editor, the Own sets button, the sentences that mention them) and unwraps `<!-- @free -->` wording. With nothing in the page there is nothing to reach by keyboard, and no address leads anywhere (the only routes are the four games).
- **Defence in depth in `bank.js`:** with `own: false` there is no Other subject, `ownSets()` is always empty, add, update, delete, move and import all refuse, and `saveSets()` never writes. That last point matters because every edition shares one browser store: a taster that rewrote the sets would wipe a teacher's own sets made in another edition. Tested with a saved set.
- **Whole bank removed, not just the editor:** the modal also held "Teams' wrong answers" (with Clear) and the backup. They went with it, since the brief asks for the question bank to go. The taster's About panel no longer promises a way to clear a team's history; the data stays in the browser's local storage only. **For Rob:** if you would like a slim "Teams' history" panel in the taster (no question editing), say so.
- **Taster guide:** `docs/teacher-guide.html` marks own-question content `own-only`; `node tools/make-guide.js --taster` prints `dist/teacher-guide-taster.pdf` without it, and `make-editions` puts that one in the taster's zip (still named teacher-guide.pdf).

## Shared "asked" record and questions to come back to (1.8.3)
- **Why one record:** the games each chose questions their own way, so moving from one game to another on the same topic could repeat questions. The record now lives in `bank.js` (`asked`, `markAsked`, `preferred`, `retryTest`), keyed by subject, board and course like Hex Hunt's old one, which is copied in on first use.
- **When a question counts as asked:** when it is drawn (Over the Edge, Outpace, Hex Hunt) or its tile is opened (Category Clash, so the 12 tiles dealt onto a board are not all counted as asked at once).
- **Order:** (1) questions a playing team got wrong last time, and questions no game has asked, half and half when both exist, (2) only then the one asked longest ago. Within a game nothing repeats until the topic is used up (unchanged). The 0.5 share (`RETRY_SHARE`) is a judgement: new questions still dominate a lesson, but a wrong answer is seen again within a couple of questions.
- **"Wrong last time" settles itself:** a wrong answer is logged with the counter of the moment (`at`); a question counts as to come back to only while the wrong answer is not older than the last time it was asked. So it stops once the class gets it right, and class-mode Undo removes it. Wrong answers logged before this version have no counter and count until the question is next asked.
- **Not done:** no button to forget what has been asked (it cycles by itself once everything has been asked); and it is per browser, like the rest of the saved data.

## Reels end with a call to action (1.8.3)

The five reels now carry a 4 s call to action in the video ("Turn your classroom into a game show", "Play free now on Tes", "Link in bio", the host waving bottom right) at the owner's request, replacing the earlier plan to leave it to the caption. Cost: reels 1 and 3 no longer loop cleanly, and the host and "Link in bio" sit inside the platforms' bottom 450 px (the host was placed there on purpose). Recording tools only; no shipped game code changed.

## Reel music made for each reel (1.8.3)

The reels used the one launcher loop under every video, which did not follow the cuts or the new call to action. Each reel now has its own short original score (`tools/video/reels/score.py`), timed to its fall, escape or cuts and ending with a fanfare tag as the call to action starts. Reel 3 keeps its quiet, slow-motion feel with a soft pad and celesta instead of drums. The sfx-only versions are unchanged. Recording tools only.

## Reel 6: a question-and-countdown reel (1.8.3)

Reel 6 ("Answer before it falls") is built for sharing rather than for explaining the product: a named audience on frame 1, a famous question with a countdown that ends on the jackpot fall, a reveal with the real science, and two prompts (comment, then tag a friend) before the usual call to action. It reuses the jackpot take with its caption removed and the reel 5 score. Recording tools only; no shipped game code changed.

## Reels 7 to 9: comment-for-the-link end card (1.8.3)

Three more reels aimed at teachers (and students, who share to their teachers), each ending "Comment GAME and I'll send you the link" instead of "Link in bio". The video cannot send the link: the owner replies or sets up a keyword auto-reply. Recording tools only.
