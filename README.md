# FMV Agent

Plays FMV (full-motion video) games by itself on Windows. It watches the game window, notices when the game asks you
to choose, asks Claude Haiku which option to take, and clicks it.

![The agent answers a phone call and then begs an attacker for mercy](docs/demo.gif)

*Two choices from real runs. The status bar and the green boxes were added afterwards.*

It is made for any windowed or borderless FMV game. Each game needs one small config file and, for good accuracy, a
few example screenshots. So far it has been tested on one commercial game, The Serena Villa Files, and on the demo game
in this repository. Other games may need tuning.

This project is not connected to the makers of any game.

## Privacy

- The agent sends pictures of the game window to the Anthropic API each time it needs a decision. With
  `send_subtitles: true` it also sends recent subtitles.
- If window capture fails, the agent prints "using screen-area capture" and copies that part of the screen instead.
  **Anything that covers the game is then in the picture that is sent**, such as a chat window or a notification.
- Pop-ups that are drawn inside the game window, such as Steam notifications with the names of your friends, are sent
  and saved with the picture. Turn off the Steam overlay for the game to prevent this.
- Frames that Claude rejected, dry-run pictures and a log of the calls stay on your computer, in `games\<name>\`.
- `--no-api` sends nothing to Anthropic.
- The window is found by its exact title. Close other windows with the same title.

## Setup

You need Windows 10 or 11, Python 3.12, and a [Claude API key](https://platform.claude.com/).

```powershell
git clone https://github.com/alchristleo/fmv-agent.git C:\fmv-agent
cd C:\fmv-agent
py -3.12 -m venv .venv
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
`examples\normal\`. Only the newest `max_rejected_frames` (200) are kept.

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

The agent also pauses for 10 seconds when you move the mouse. It beeps and pauses when it is stuck, and looks again
after 12 seconds, up to 12 times in one run. It stops at a screen that offers the next chapter or episode. Set
`stop_at_chapter_end: false` to play on.

If the game has the symbol pictures described under "Unlocking a chapter map", the agent also uses them to notice that
the game is waiting: the back button shows, but the player controls do not. This finds choices that the local detection
misses.

## Unlocking a chapter map

Some games show a map of each chapter with every scene and branch. After you have played a chapter once, this plays
the branches that you have not seen:

![The agent finds a locked branch on the chapter map, plays it and returns to the map](docs/unlock.gif)

*One branch from a real run, cut from about 75 seconds. The status bar and the green boxes were added afterwards.*

```powershell
.venv\Scripts\python.exe unlock.py --game <name>
```

Open the chapter map before the first run. The program then repeats these steps until every branch is seen:

1. Find a card with an unseen branch. A branch is unseen when it has a padlock, or when its line stops at its symbol.
2. Open that card, and skip to the choice.
3. Take the unseen option. If the map shows that this was the wrong one, try the next option.
4. Let the new scene play, then go back to the map. A new scene has no skip button, so the scene is over when the
   skip button comes back.

It leaves a card alone after 6 visits that open nothing, or 2 that find no new option to try. It lists those cards at
the end. F9, F10 and the mouse pause work as they do in `agent.py`. `--record run.mp4` saves a video of the run.

The program needs four small pictures from your game in `games\<name>\map\`. Cut them from a window picture that is
1280 pixels wide:

| File | Picture |
|---|---|
| `padlock.png` | The padlock on the map, zoomed out fully |
| `skip.png` | The button that skips to the next choice |
| `playing.png` | A button that shows only while a video plays, such as rewind |
| `back.png` | The button that opens the map. Leave out its edge, so that it matches on light and dark scenes |

A fifth picture, `marker.png`, is optional. It is the symbol that the game puts on things to click in a scene, such as
an eye. With it, such screens are handled without Claude.

This was tested on one game. The map must zoom with the mouse wheel and move when you drag it, and its background must
stay still. The distances between cards and symbols are at the top of `fmv/chapter_map.py`.

The first run saves the empty map in `games\<name>\state\empty_map.png`. Delete that file when a chapter has a
different background.

## Choice policy

| `policy` | Picks |
|---|---|
| `explore` | An option not picked before on the same choice. Good for finding every ending |
| `first` | The first option |
| `random` | Any option |
| `"goal: be kind to everyone"` | What Claude thinks fits the goal. A choice that comes back in the same run gets an option picked less often |

## Quick-time events

![The agent clicks two closing rings on time and swipes to cut ropes](docs/qte.gif)

*Three events from real runs. The status bar was added afterwards.*

With `qte_actions: true` the agent does what a quick-time event asks for: swipe, click, fast clicks, hold or a key. When a circle shrinks onto a fixed one, it times the click itself, without Claude, because an answer would come too late.
It is off by default, and then such events are only logged. Reacting takes about 2 to 3 seconds because Claude reads
the screen first, so events with a shorter timer will be missed.

## Cost controls

- `max_usd_per_session` (default $1.00) and `max_calls_per_hour` (default 300) stop the agent when reached.
- Cost is calculated from the token usage the API returns. Every call is logged in `logs\calls.jsonl`. A call that
  timed out returns no usage, so it is logged without a cost.
- Decisions are at least `cooldown_s` (3 seconds) apart. One decision makes at most two calls, or four when a single
  option is checked again.

### Example: what one game cost

API calls logged for The Serena Villa Files on December 15 and 16, 2026, at list prices. They include some test calls
made during development. Some parts of the game were played by hand, so a fully automatic run can cost more.

| Model | Calls | Input tokens | Output tokens | Cost |
|---|---|---|---|---|
| Claude Haiku 5.5 | 787 | 2,106,717 (79% read from cache) | 72,910 | $0.098 |
| Claude Haiku 4.5 (fallback) | 3 | 6,906 | 168 | $0.008 |
| **Total** | **790** | **2,113,623** | **73,078** | **$0.106** |

A Haiku 5.5 call took about 1.5 seconds and cost about $0.000125 on average. Four calls timed out and have no logged cost.

All 790 calls by the type of screen the model found:

| Screen | Calls | Cost |
|---|---|---|
| Choice | 285 | $0.045 |
| Dialogue | 320 | $0.038 |
| Other | 118 | $0.012 |
| Quick-time event | 27 | $0.006 |
| Menu | 36 | $0.005 |
| Timed out | 4 | not logged |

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

## License

[MIT](LICENSE). The small pictures in `games/*/map/` show parts of the games' own interfaces, and the GIFs in `docs/`
show footage from The Serena Villa Files. They belong to their owners and are not covered by the MIT License.
