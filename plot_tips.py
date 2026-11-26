"""Plot phase-singularity trajectories in (x, y, t) from the viewer's tips.csv.
 
Usage:
    python scripts/plot_tips.py [tips.csv] [--save plot.png]
 
Each singularity (one id) is a line through space-time. A circle marks where
it was born and a cross where it died. A track still alive when recording
stopped has no cross: its lifetime is at least the value printed.
"""
 
import argparse
import csv
from collections import defaultdict
 
import matplotlib.pyplot as plt
 
 
def load_tracks(path):
    """Read t,id,x,y rows into {id: [(t, x, y), ...]} sorted by time."""
    tracks = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            tracks[int(row["id"])].append((float(row["t"]), float(row["x"]), float(row["y"])))
    for points in tracks.values():
        points.sort()
    return dict(tracks)
 
 
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="?", default="tips.csv")
    parser.add_argument("--save", help="write the figure to this file instead of opening a window")
    args = parser.parse_args()
 
    tracks = load_tracks(args.csv)
    if not tracks:
        raise SystemExit(f"no tips in {args.csv}")
    t_first = min(p[0][0] for p in tracks.values())
    t_last = max(p[-1][0] for p in tracks.values())
 
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(projection="3d")
    colours = plt.colormaps["tab10"]
 
    print(f"{'id':>4} {'born':>9} {'died':>9} {'lifetime':>9}")
    for k, (tid, points) in enumerate(sorted(tracks.items())):
        t, x, y = zip(*points)
        colour = colours(k % 10)
        ax.plot(x, y, t, color=colour, linewidth=1.2, label=f"id {tid}")
 
        born_at_start = t[0] == t_first  # already there when recording began
        alive_at_end = t[-1] == t_last   # still there when recording stopped
        if not born_at_start:
            ax.scatter(x[0], y[0], t[0], color=colour, marker="o", s=30)
        if not alive_at_end:
            ax.scatter(x[-1], y[-1], t[-1], color=colour, marker="x", s=40)
 
        lifetime = t[-1] - t[0]
        died = "-" if alive_at_end else f"{t[-1]:.1f}"
        bound = ">=" if (born_at_start or alive_at_end) else "  "
        print(f"{tid:>4} {t[0]:>9.1f} {died:>9} {bound}{lifetime:>7.1f}")
 
    ax.set_xlabel("x (grid)")
    ax.set_ylabel("y (grid)")
    ax.set_zlabel("t")
    ax.invert_yaxis()  # row 0 is the top of the window, as in the viewer
    ax.set_title("Phase-singularity trajectories")
    if len(tracks) <= 10:
        ax.legend(loc="upper left")
 
    if args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print(f"saved {args.save}")
    else:
        plt.show()  # drag to rotate
 
 
if __name__ == "__main__":
    main()
 