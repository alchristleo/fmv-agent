"""A tiny stand-in for an FMV game: a moving scene, then a choice with two buttons, repeated."""
import random
import sys
import tkinter as tk
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fmv import win

CHOICES = [("Open the door", "Walk away"), ("Tell the truth", "Say nothing"), ("Call the police", "Follow him")]
W, H = 960, 540


class Game:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("FMV Agent Demo Game")
        self.c = tk.Canvas(self.root, width=W, height=H, highlightthickness=0)
        self.c.pack()
        self.round = 0
        self.scene(40)

    def scene(self, left):
        self.c.delete("all")
        for _ in range(60):
            x, y = random.randrange(W), random.randrange(H)
            self.c.create_rectangle(x, y, x + 200, y + 140, outline="",
                                    fill=f"#{random.randrange(0x303030, 0xC0C0C0):06x}")
        if left:
            self.root.after(80, self.scene, left - 1)
        else:
            self.choice()

    def choice(self):
        for i, text in enumerate(CHOICES[self.round % len(CHOICES)]):
            x = W * (0.3 + 0.4 * i)
            tag = f"option{i}"
            self.c.create_rectangle(x - 130, 420, x + 130, 480, fill="#203080", outline="white", tags=tag)
            self.c.create_text(x, 450, text=text, fill="white", font=("Segoe UI", 18, "bold"), tags=tag)
            self.c.tag_bind(tag, "<Button-1>", lambda e, t=text: self.picked(t))

    def picked(self, text):
        print(f"GAME: player picked {text!r}", flush=True)
        self.round += 1
        self.scene(40)


if __name__ == "__main__":
    win.set_dpi_aware()
    Game().root.mainloop()
