"""Defaults come from /config.yaml. games/<name>/config.yaml overrides them for one game."""
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
POLICIES = ("random", "first", "explore")


@dataclass(frozen=True)
class Config:
    window_title: str
    no_click_zones: list
    neutral_point: list
    policy: str
    act_on_menu: bool
    qte_actions: bool
    qte_seconds: float
    sample_fps: float
    choice_threshold: float
    knn_k: int
    still_threshold: float
    changed_threshold: float
    dark_mean: float
    flat_std: float
    debounce_s: float
    model: str
    fallback_model: str
    prices: dict
    api_timeout_s: float
    send_subtitles: bool
    decision_deadline_s: float
    single_option_recheck_s: float
    layout_similarity: float
    verify_s: float
    keyboard_next: str
    keyboard_confirm: str
    cooldown_s: float
    ignore_text_s: float
    loop_s: float
    user_mouse_pause_s: float
    stop_at_chapter_end: bool
    map_trace: bool
    max_rejected_frames: int
    max_calls_per_hour: int
    max_usd_per_session: float
    game_dir: Path

    @property
    def goal(self) -> str | None:
        return self.policy[5:].strip() if self.policy.startswith("goal:") else None


def load(game: str | None) -> Config:
    games = sorted(p.parent for p in (ROOT / "games").glob("*/config.yaml"))
    if game is None:
        if len(games) != 1:
            raise SystemExit(f"Pick a game with --game. Found: {[g.name for g in games]}")
        game_dir = games[0]
    else:
        game_dir = ROOT / "games" / game
        if game_dir not in games:
            raise SystemExit(f"No games/{game}/config.yaml. Found: {[g.name for g in games]}")
    values = yaml.safe_load((ROOT / "config.yaml").read_text("utf-8"))
    values |= yaml.safe_load((game_dir / "config.yaml").read_text("utf-8")) or {}
    return build(values, game_dir)


def build(values: dict, game_dir: Path) -> Config:
    known = {f.name for f in fields(Config)} - {"game_dir"}
    if bad := set(values) ^ known:
        raise SystemExit(f"Unknown or missing config keys: {sorted(bad)}")
    cfg = Config(**values, game_dir=game_dir)
    if cfg.policy not in POLICIES and not cfg.goal:
        raise SystemExit(f'policy must be one of {POLICIES} or "goal: <text>", got {cfg.policy!r}')
    if not cfg.window_title:
        raise SystemExit("Set window_title in the game's config.yaml")
    if cfg.max_rejected_frames < 1:
        raise SystemExit("max_rejected_frames must be at least 1")
    for m in (cfg.model, cfg.fallback_model):
        if m not in cfg.prices:
            raise SystemExit(f"Add a price for {m} so its cost can be tracked")
    return cfg
