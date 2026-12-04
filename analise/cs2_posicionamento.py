"""
cs2_posicionamento.py
=====================
Posicionamento por janela de tempo (revisão do TCC, P2-06).

Compara duas equipes no mesmo mapa, por lado, em janelas de tempo após o fim do
freeze time (0–15 s, 15–30 s e 30–60 s, fixadas antes da execução). Diferenças
em relação aos mapas de calor da análise exploratória:

  - normalização pela exposição: cada célula mostra a FRAÇÃO das posições
    amostradas da equipe naquela janela (soma 1 por painel), de modo que
    equipes com números diferentes de rounds ficam comparáveis;
  - escala de cores comum às duas equipes em cada lado e janela;
  - só jogadores vivos e só rounds ainda em andamento em cada instante.

Uso:
  python analise/cs2_posicionamento.py --db cs2.db --mapa de_mirage \
      --equipes FURIA Vitality --output results/posicionamento
"""

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # raiz: cs2_common
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cs2_common import TICKRATE, canonical_team
from cs2_eda import _map_display_name, _map_extent_game, _radar_grayscale

log = logging.getLogger("cs2_posicionamento")
WINDOWS = [(0, 15), (15, 30), (30, 60)]      # segundos após o freeze time
BINS, SIGMA = 120, 2.0


def load(db_path: str, map_name: str) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{Path(db_path).as_posix()}?mode=ro", uri=True)
    try:
        df = pd.read_sql(f"""
            SELECT pt.pos_x AS x, pt.pos_y AS y, pt.team_label AS side, mp.team_name AS team,
                   pt.match_id, pt.round_num,
                   (pt.tick - r.tick_freeze_end) * 1.0 / {TICKRATE} AS t
            FROM player_ticks pt
            JOIN matches m        ON m.id = pt.match_id
            JOIN match_players mp ON mp.match_id = pt.match_id AND mp.steam_id = pt.steam_id
            JOIN rounds r         ON r.match_id = pt.match_id AND r.round_num = pt.round_num
            WHERE m.map_name = ? AND pt.alive = 1 AND pt.round_num > 0
              AND pt.team_label IN ('T', 'CT')
              AND pt.tick >= r.tick_freeze_end AND pt.tick <= r.tick_round_end
              AND pt.tick < r.tick_freeze_end + {max(w[1] for w in WINDOWS) * TICKRATE}
        """, con, params=(map_name,))
    finally:
        con.close()
    df["team"] = df["team"].map(canonical_team)
    return df


def density(x, y, extent):
    x0, x1, y0, y1 = extent
    H, _, _ = np.histogram2d(x, y, bins=BINS, range=[[x0, x1], [y0, y1]])
    H = gaussian_filter(H.T, sigma=SIGMA)
    return H / H.sum() if H.sum() else H


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="Posicionamento por janela de tempo")
    ap.add_argument("--db", default="cs2.db")
    ap.add_argument("--mapa", default="de_mirage")
    ap.add_argument("--equipes", nargs=2, default=["FURIA", "Vitality"])
    ap.add_argument("--output", "-o", default="results/posicionamento")
    args = ap.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    df = load(args.db, args.mapa)
    df = df[df["team"].isin(args.equipes)]
    extent = _map_extent_game(args.mapa)
    gray = _radar_grayscale(args.mapa)
    stats = []
    for side, cmap, title in (("CT", "Blues", "CT"), ("T", "Reds", "TR")):
        fig, axes = plt.subplots(2, len(WINDOWS), figsize=(4.2 * len(WINDOWS), 8.6))
        for j, (a, b) in enumerate(WINDOWS):
            dens = {}
            for team in args.equipes:
                s = df[(df["team"] == team) & (df["side"] == side) & (df["t"] >= a) & (df["t"] < b)]
                dens[team] = density(s["x"].to_numpy(), s["y"].to_numpy(), extent)
                stats.append({"lado": title, "janela": f"{a}-{b} s", "equipe": team,
                              "amostras": len(s), "rounds": s[["match_id", "round_num"]]
                              .drop_duplicates().shape[0],
                              "mapas": s["match_id"].nunique()})
            vmax = max(d.max() for d in dens.values())
            for i, team in enumerate(args.equipes):
                ax = axes[i, j]
                if gray is not None:
                    ax.imshow(gray, extent=extent, origin="upper", zorder=1)
                d = dens[team]
                ax.imshow(np.ma.masked_where(d < vmax * 0.01, d), extent=extent, origin="lower",
                          cmap=cmap, norm=mcolors.PowerNorm(0.45, vmin=0, vmax=vmax),
                          alpha=0.85, zorder=2, interpolation="bilinear")
                st = stats[-len(args.equipes) + i]
                ax.set_title(f"{team}, {a}–{b} s ({st['rounds']} rounds)", fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
                ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3])
        fig.suptitle(f"Posicionamento como {title} em {_map_display_name(args.mapa)}, por tempo após o "
                     f"fim do freeze time\n(fração das posições da equipe; escala comum por janela)",
                     fontsize=12)
        fig.tight_layout()
        fig.savefig(out / f"fig_posicionamento_{args.mapa}_{side}.png", dpi=180)
        plt.close(fig)
    pd.DataFrame(stats).to_csv(out / "posicionamento_amostras.csv", index=False)
    log.info(f"💾 Resultados em {out}/")
    print(pd.DataFrame(stats).to_string(index=False))


if __name__ == "__main__":
    main()
