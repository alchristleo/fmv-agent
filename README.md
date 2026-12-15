# FMV Agent

Plays FMV (full-motion video) games by itself on Windows. It watches the game window, notices when the game asks you
to choose, asks Claude Haiku which option to take, and clicks it.

It works with any windowed or borderless FMV game. Each game needs one small config file and, for good accuracy, a
few example screenshots.

## Setup

You need Windows 10 or 11, Python 3.11 or 3.12, and a [Claude API key](https://platform.claude.com/).

```powershell
cd C:\fmv-agent
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
setx ANTHROPIC_API_KEY "your-key"
```

Open a new terminal after `setx`. The first run downloads the detection model (about 150 MB).

**Set a monthly spend limit for this API key in the Claude Console before you use it.** The limits in `config.yaml`
only apply to one run of the agent.

## Try it without a game

Start the demo game in one terminal and the agent in another. `--no-api` is free and needs no key.

```powershell
.venv\Scripts\python.exe tools\demo_game.py
.venv\Scripts\python.exe agent.py --game demo --no-api
```

## Add your game

1. Start the game and find its exact window title:
   `.venv\Scripts\python.exe tools\collect.py --list-windows`
2. Create `games\<name>\config.yaml`:

   ```yaml
   window_title: "My FMV Game"
   no_click_zones:
     - [0.0, 0.0, 0.08, 0.12]   # back button: left, top, right, bottom as fractions of the game area
   ```

Any key from the main `config.yaml` can be overridden there. Examples, logs and remembered choices are stored in the
same folder, so games do not affect each other. Git ignores them.

## Collect examples

```powershell
.venv\Scripts\python.exe tools\collect.py --game <name>
```

Play normally. Press **F7** on a choice screen, **F8** on a normal scene, and **F10** to quit. Aim for 10 to 20 of
each, from different scenes. For normal frames, prefer still shots with subtitles, because they look most like
choices.

Without examples in both folders the agent only notices choices with two or more separate texts on screen. A picture that stays the same for `loop_s` seconds is checked as well, which finds screens with clickable icons and no text. Add examples for games whose picture options have a timer, because this check is slow.

Frames that Claude rejected are saved in `examples\normal_candidates\`. Check them and move the correct ones to
`examples\normal\`.

## Tune the thresholds

Record some gameplay as an MP4, then run:

```powershell
.venv\Scripts\python.exe tools\replay.py recording.mp4 --game <name> --labels choices.csv
```

`choices.csv` has one `start,end` line in seconds for each choice screen. The tool reports detected choices, false
alarms per hour and detection delay. It makes no API calls. Trigger frames are saved in `logs\replay\`.

| Problem | Change |
|---|---|
| False alarms | Add those frames to `examples\normal`, then raise `choice_threshold`. Raise `ignore_text_s` if the same signs come back, or `loop_s` if long still shots trigger |
| Missed choices | Add those frames to `examples\choice`, then lower `choice_threshold` |
| Choices missed because the background moves | Raise `still_threshold` |

## Run

```powershell
.venv\Scripts\python.exe agent.py --game <name> --dry-run
.venv\Scripts\python.exe agent.py --game <name>
```

| Flag | Effect |
|---|---|
| `--dry-run` | Calls Claude, but shows the click point in a window and saves it in `logs\dry_run\` |
| `--no-api` | Uses local OCR instead of Claude. Free. Cannot tell menus or locked options from real choices |

| Key | Effect |
|---|---|
| F9 | Pause or resume |
| F10 | Stop |

The agent also pauses for 10 seconds when you move the mouse. It beeps and pauses when it needs you.

## Choice policy

| `policy` | Picks |
|---|---|
| `explore` | An option not picked before on the same choice. Good for finding every ending |
| `first` | The first option |
| `random` | Any option |
| `"goal: be kind to everyone"` | What Claude thinks fits the goal |

## Quick-time events

With `qte_actions: true` the agent does what a quick-time event asks for: swipe, click, fast clicks, hold or a key. When a circle shrinks onto a fixed one, it times the click itself, without Claude, because an answer would come too late.
It is off by default, and then such events are only logged. Reacting takes about 2 to 3 seconds because Claude reads
the screen first, so events with a shorter timer will be missed.

## Cost controls

- `max_usd_per_session` (default $1.00) and `max_calls_per_hour` (default 300) stop the agent when reached.
- Cost is calculated from the token usage the API returns. Every call is logged in `logs\calls.jsonl`. A call that
  timed out returns no usage, so it is logged without a cost.
- Decisions are at least `cooldown_s` (3 seconds) apart. One decision makes at most two calls, or four when a single
  option is checked again.

## When something goes wrong

| Message | Meaning |
|---|---|
| "blocking synthetic input" | The game ignores simulated clicks and keys. If it runs as administrator, run the agent as administrator too |
| "no usable options were found 3 times" | The screen waits for something the agent cannot see, such as options that appear on hover, or every option is locked |
| "using screen-area capture" | Window capture failed. Keep the game window uncovered |

Games with anti-cheat or online play may forbid automation. Check the rules of your game first.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest
```
