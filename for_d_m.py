# %%
import numpy as np
import pandas as pd
import matplotlib
from matplotlib.colors import Normalize
from matplotlib.widgets import Button, Slider, RadioButtons

from mpl_toolkits.mplot3d import proj3d

possible_systems = ["Pt3", "Pt6", "CONTCAR", "silicene"]  # , "ZNO78"]
GAME_TITLE = "FIND THE POINT OF LOWEST ENERGY. COMPETE AGAINST THE AI!"
FONT_SCALE = 1.5
FONT_FAMILY = ["DejaVu Serif", "STIXGeneral", "serif"]

CPK_COLORS = {
    "H": "#FFFFFF",
    "He": "#D9FFFF",
    "Li": "#CC80FF",
    "Be": "#C2FF00",
    "B": "#FFB5B5",
    "C": "#909090",
    "N": "#3050F8",
    "O": "#FF0D0D",
    "F": "#90E050",
    "Ne": "#B3E3F5",
    "Na": "#AB5CF2",
    "Mg": "#8AFF00",
    "Al": "#BFA6A6",
    "Si": "#F0C8A0",
    "P": "#FF8000",
    "S": "#FFFF30",
    "Cl": "#1FF01F",
    "Ar": "#80D1E3",
    "K": "#8F40D4",
    "Ca": "#3DFF00",
    "Sc": "#E6E6E6",
    "Ti": "#BFC2C7",
    "V": "#A6A6AB",
    "Cr": "#8A99C7",
    "Mn": "#9C7AC7",
    "Fe": "#E06633",
    "Co": "#F090A0",
    "Ni": "#50D050",
    "Cu": "#C88033",
    "Zn": "#7D80B0",
    "Ga": "#C28F8F",
    "Ge": "#668F8F",
    "As": "#BD80E3",
    "Se": "#FFA100",
    "Br": "#A62929",
    "Kr": "#5CB8D1",
    "Rb": "#702EB0",
    "Sr": "#00FF00",
    "Y": "#94FFFF",
    "Zr": "#94E0E0",
    "Nb": "#73C2C9",
    "Mo": "#54B5B5",
    "Tc": "#3B9E9E",
    "Ru": "#248F8F",
    "Rh": "#0A7D8C",
    "Pd": "#006985",
    "Ag": "#C0C0C0",
    "Cd": "#FFD98F",
    "In": "#A67573",
    "Sn": "#668080",
    "Sb": "#9E63B5",
    "Te": "#D47A00",
    "I": "#940094",
    "Xe": "#429EB0",
    "Cs": "#57178F",
    "Ba": "#00C900",
    "La": "#70D4FF",
    "Ce": "#FFFFC7",
    "Pr": "#D9FFC7",
    "Nd": "#C7FFC7",
    "Pm": "#A3FFC7",
    "Sm": "#8FFFC7",
    "Eu": "#61FFC7",
    "Gd": "#45FFC7",
    "Tb": "#30FFC7",
    "Dy": "#1FFFC7",
    "Ho": "#00FF9C",
    "Er": "#00E675",
    "Tm": "#00D452",
    "Yb": "#00BF38",
    "Lu": "#00AB24",
    "Hf": "#4DC2FF",
    "Ta": "#4DA6FF",
    "W": "#2194D6",
    "Re": "#267DAB",
    "Os": "#266696",
    "Ir": "#175487",
    "Pt": "#D0D0E0",
    "Au": "#FFD123",
    "Hg": "#B8B8D0",
    "Tl": "#A6544D",
    "Pb": "#575961",
    "Bi": "#9E4FB5",
    "Po": "#AB5C00",
    "At": "#754F45",
    "Rn": "#428296",
    "Fr": "#420066",
    "Ra": "#007D00",
    "Ac": "#70ABFA",
    "Th": "#00BAFF",
    "Pa": "#00A1FF",
    "U": "#008FFF",
    "Np": "#0080FF",
    "Pu": "#006BFF",
    "Am": "#545CF2",
    "Cm": "#785CE3",
    "Bk": "#8A4FE3",
    "Cf": "#A136D4",
    "Es": "#B31FD4",
    "Fm": "#B31FBA",
    "Md": "#B30DA6",
    "No": "#BD0D87",
    "Lr": "#C70066",
}


def scaled_font_size(size):
    return int(np.ceil(size * FONT_SCALE))


def choose_random_system(exclude=None):
    if len(possible_systems) == 0:
        raise ValueError("possible_systems is empty.")

    if exclude is not None and len(possible_systems) > 1:
        candidates = [
            system for system in possible_systems if system != exclude]
        return candidates[np.random.randint(len(candidates))]

    return possible_systems[np.random.randint(len(possible_systems))]


chosen_system = choose_random_system()


def ensure_interactive_backend():
    backend = matplotlib.get_backend().lower()
    if "agg" in backend:
        for candidate in ("TkAgg", "Qt5Agg", "QtAgg"):
            try:
                matplotlib.use(candidate, force=True)
                break
            except Exception:
                continue


ensure_interactive_backend()
import matplotlib.pyplot as plt  # noqa: E402


def get_system_paths(system_name: str):
    return (
        f"energy_surface_of_{system_name}.csv",
        f"{system_name}.xyz",
    )


def get_required_columns(df: pd.DataFrame):
    col_lookup = {c.lower().strip(): c for c in df.columns}
    required = ["position_x", "position_y", "position_z", "bo_mu"]
    missing = [c for c in required if c not in col_lookup]
    if missing:
        found = list(df.columns)
        raise ValueError(
            f"Missing required columns: {missing}. "
            f"Found columns: {found}"
        )
    return [col_lookup[c] for c in required]


def load_xyz(file_path: str):
    with open(file_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines() if line.strip()]

    if len(lines) < 3:
        raise ValueError(f"XYZ file {file_path} is too short.")

    atom_count = int(lines[0])
    atom_lines = lines[2:2 + atom_count]
    if len(atom_lines) != atom_count:
        raise ValueError(
            f"XYZ file {file_path} expected {atom_count} atoms, "
            f"found {len(atom_lines)}."
        )

    symbols = []
    coords = []
    for line in atom_lines:
        parts = line.split()
        if len(parts) < 4:
            continue
        symbols.append(parts[0])
        coords.append([float(parts[1]), float(parts[2]), float(parts[3])])

    if len(coords) == 0:
        raise ValueError(f"No valid atom coordinates found in {file_path}.")

    return symbols, np.array(coords, dtype=float)


def set_axes_equal_3d(ax, xyz):
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]

    x_mid = 0.5 * (x.max() + x.min())
    y_mid = 0.5 * (y.max() + y.min())
    z_mid = 0.5 * (z.max() + z.min())
    max_range = 0.5 * max(x.max() - x.min(), y.max() -
                          y.min(), z.max() - z.min())

    if max_range == 0:
        max_range = 1.0

    ax.set_xlim(x_mid - max_range, x_mid + max_range)
    ax.set_ylim(y_mid - max_range, y_mid + max_range)
    ax.set_zlim(z_mid - max_range, z_mid + max_range)


def plot_cluster_molecule(ax, symbols, coords):
    element_colors = {
        element: CPK_COLORS.get(element, "#B0B0B0")
        for element in set(symbols)
    }

    atom_sizes = {
        "H": 80,
        "C": 160,
        "N": 170,
        "O": 180,
        "Pt": 320,
    }
    cov_radii = {
        "H": 0.31,
        "C": 0.76,
        "N": 0.71,
        "O": 0.66,
        "Pt": 1.36,
    }

    artists = []
    used_labels = set()
    for atom_index, element in enumerate(symbols):
        label = element if element not in used_labels else None
        used_labels.add(element)
        artist = ax.scatter(
            [coords[atom_index, 0]],
            [coords[atom_index, 1]],
            [coords[atom_index, 2]],
            s=atom_sizes.get(element, 150),
            color=[element_colors[element]],
            edgecolor="black",
            linewidth=0.5,
            alpha=0.95,
            label=label,
        )
        artists.append(artist)

    n_atoms = len(symbols)
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            rij = np.linalg.norm(coords[i] - coords[j])
            ri = cov_radii.get(symbols[i], 0.77)
            rj = cov_radii.get(symbols[j], 0.77)
            bond_cutoff = 1.25 * (ri + rj)
            if rij <= bond_cutoff:
                line = ax.plot(
                    [coords[i, 0], coords[j, 0]],
                    [coords[i, 1], coords[j, 1]],
                    [coords[i, 2], coords[j, 2]],
                    color="#7a7a7a",
                    linewidth=2.0,
                    alpha=0.8,
                    zorder=0,
                )
                artists.extend(line)

    return artists


def load_system_payload(system_name: str):
    csv_path, cluster_xyz_path = get_system_paths(system_name)
    df = pd.read_csv(csv_path)
    x_col, y_col, z_col, bo_col = get_required_columns(df)

    data = df[[x_col, y_col, z_col, bo_col]].dropna().reset_index(drop=True)
    if len(data) < 3:
        raise ValueError("Need at least 3 valid rows with x, y, z, bo_mu.")

    sample = data.sample(n=3).reset_index(drop=True)
    cluster_symbols, cluster_coords = load_xyz(cluster_xyz_path)

    return {
        "csv_path": csv_path,
        "cluster_xyz_path": cluster_xyz_path,
        "x_col": x_col,
        "y_col": y_col,
        "z_col": z_col,
        "bo_col": bo_col,
        "data": data,
        "sample": sample,
        "cluster_symbols": cluster_symbols,
        "cluster_coords": cluster_coords,
    }


def main():
    system_state = {"name": chosen_system}
    payload = load_system_payload(system_state["name"])

    x_col = payload["x_col"]
    y_col = payload["y_col"]
    z_col = payload["z_col"]
    bo_col = payload["bo_col"]
    data = payload["data"]
    sample = payload["sample"]
    cluster_symbols = payload["cluster_symbols"]
    cluster_coords = payload["cluster_coords"]

    print(f"System: {system_state['name']}")
    print("Randomly selected 3 positions:")
    for i, row in sample.iterrows():
        print(
            f"{i + 1}. x={row[x_col]:.6f}, y={row[y_col]:.6f}, "
            f"z={row[z_col]:.6f}, energy={row[bo_col]}"
        )

    matplotlib.rcParams["font.size"] = (
        matplotlib.rcParams["font.size"] * FONT_SCALE
    )
    matplotlib.rcParams["font.family"] = FONT_FAMILY

    fig = plt.figure(figsize=(11, 8))
    title_artist = fig.suptitle(
        GAME_TITLE,
        y=0.99,
        fontsize=scaled_font_size(14),
        fontweight="bold",
        fontstyle="italic",
    )
    ax = fig.add_subplot(111, projection="3d")

    xs = sample[x_col].to_numpy()
    ys = sample[y_col].to_numpy()
    zs = sample[z_col].to_numpy()
    bo_vals = sample[bo_col].to_numpy()

    all_xs = data[x_col].to_numpy()
    all_ys = data[y_col].to_numpy()
    all_zs = data[z_col].to_numpy()
    all_bo_vals = data[bo_col].to_numpy()

    cluster_artists = plot_cluster_molecule(
        ax, cluster_symbols, cluster_coords)

    norm = Normalize(vmin=float(np.min(all_bo_vals)),
                     vmax=float(np.max(all_bo_vals)))

    sample_plot = ax.scatter(
        xs,
        ys,
        zs,
        s=95,
        c=bo_vals,
        cmap="viridis",
        norm=norm,
        edgecolor="black",
        # label="Random 3",
    )

    sample_text_artists = []
    for _, row in sample.iterrows():
        text_artist = ax.text(
            row[x_col],
            row[y_col],
            row[z_col],
            f"energy={row[bo_col]:.6f}",
            fontsize=scaled_font_size(11),
            color="darkred",
        )
        sample_text_artists.append(text_artist)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    colorbar = fig.colorbar(sample_plot, ax=ax, pad=0.08, shrink=0.72)
    colorbar.set_label("energy ")
    combined_xyz = np.vstack(
        [cluster_coords, np.column_stack([all_xs, all_ys, all_zs])]
    )
    set_axes_equal_3d(ax, combined_xyz)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        fontsize=scaled_font_size(8),
        borderaxespad=0.0,
    )

    reveal_state = {"shown": False, "all_points": None, "surface": None}
    button_ax = fig.add_axes([0.77, 0.02, 0.20, 0.06])
    reveal_button = Button(button_ax, "Reveal all points")
    reveal_button.label.set_fontsize(scaled_font_size(12))
    best_guess_ax = fig.add_axes([0.01, 0.02, 0.24, 0.06])
    best_guess_button = Button(best_guess_ax, "Show AI's best guess")
    best_guess_button.label.set_fontsize(scaled_font_size(12))
    skip_system_ax = fig.add_axes([0.79, 0.84, 0.18, 0.05])
    skip_system_button = Button(skip_system_ax, "Skip system")
    skip_system_button.label.set_fontsize(scaled_font_size(12))

    cursor_mode_left = 0.01
    cursor_mode_bottom = 0.46
    cursor_mode_height = 0.12
    fig_width, fig_height = fig.get_size_inches()
    cursor_mode_width = cursor_mode_height * (fig_height / fig_width)
    cursor_mode_ax = fig.add_axes(
        [
            cursor_mode_left,
            cursor_mode_bottom,
            cursor_mode_width,
            cursor_mode_height,
        ]
    )
    if hasattr(cursor_mode_ax, "set_box_aspect"):
        cursor_mode_ax.set_box_aspect(1)
    else:
        cursor_mode_ax.set_aspect("equal", adjustable="box")
    cursor_mode_selector = RadioButtons(
        cursor_mode_ax,
        ("Select", "Rotate"),
        active=0,
    )
    cursor_mode_ax.set_title(
        "Cursor mode",
        fontsize=scaled_font_size(9),
    )

    intelligence_ax = fig.add_axes([0.28, 0.90, 0.44, 0.03])
    intelligence_slider = Slider(
        ax=intelligence_ax,
        label="",
        valmin=1,
        valmax=100,
        valinit=20,
        valstep=1,
    )
    fig.text(
        0.50,
        0.935,
        "AI's intelligence",
        ha="center",
        va="bottom",
        fontsize=scaled_font_size(12),
    )

    plot_state = {
        "x_col": x_col,
        "y_col": y_col,
        "z_col": z_col,
        "bo_col": bo_col,
        "data": data,
        "sample": sample,
        "xs": xs,
        "ys": ys,
        "zs": zs,
        "bo_vals": bo_vals,
        "all_xs": all_xs,
        "all_ys": all_ys,
        "all_zs": all_zs,
        "all_bo_vals": all_bo_vals,
        "sorted_indices": np.argsort(all_bo_vals),
        "cluster_symbols": cluster_symbols,
        "cluster_coords": cluster_coords,
        "cluster_artists": cluster_artists,
        "sample_text_artists": sample_text_artists,
    }

    game_state = {
        "user_energy": None,
        "ai_energy": None,
        "overlay_ax": None,
        "try_again_ax": None,
        "try_again_button": None,
    }
    mode_state = {"mode": "Select"}

    def format_initial_energies(values):
        return "\n".join([f"Point {i + 1}: {val:.6f}" for i, val in enumerate(values)])

    def remove_overlay():
        if game_state["try_again_ax"] is not None:
            game_state["try_again_ax"].remove()
            game_state["try_again_ax"] = None
            game_state["try_again_button"] = None
        if game_state["overlay_ax"] is not None:
            game_state["overlay_ax"].remove()
            game_state["overlay_ax"] = None

    def on_try_again(_event):
        remove_overlay()

        if highlight["artist"] is not None:
            highlight["artist"].remove()
            highlight["artist"] = None

        if reveal_state["shown"] and reveal_state["all_points"] is not None:
            reveal_state["all_points"].remove()
            reveal_state["all_points"] = None
        reveal_state["shown"] = False
        reveal_button.label.set_text("Reveal all points")

        if best_guess_artist["shown"] and best_guess_artist["artist"] is not None:
            best_guess_artist["artist"].remove()
            best_guess_artist["artist"] = None
        best_guess_artist["shown"] = False
        best_guess_button.label.set_text("Show AI's best guess")

        game_state["user_energy"] = None
        game_state["ai_energy"] = None
        selected_status_text.set_text("Your selected energy: -")
        ai_status_text.set_text("AI selected energy: -")

        new_system = choose_random_system(exclude=system_state["name"])
        system_state["name"] = new_system
        new_payload = load_system_payload(new_system)

        plot_state["x_col"] = new_payload["x_col"]
        plot_state["y_col"] = new_payload["y_col"]
        plot_state["z_col"] = new_payload["z_col"]
        plot_state["bo_col"] = new_payload["bo_col"]
        plot_state["data"] = new_payload["data"]
        plot_state["sample"] = new_payload["sample"]
        plot_state["cluster_symbols"] = new_payload["cluster_symbols"]
        plot_state["cluster_coords"] = new_payload["cluster_coords"]

        plot_state["xs"] = plot_state["sample"][plot_state["x_col"]].to_numpy()
        plot_state["ys"] = plot_state["sample"][plot_state["y_col"]].to_numpy()
        plot_state["zs"] = plot_state["sample"][plot_state["z_col"]].to_numpy()
        plot_state["bo_vals"] = plot_state["sample"][plot_state["bo_col"]].to_numpy()

        plot_state["all_xs"] = plot_state["data"][plot_state["x_col"]].to_numpy()
        plot_state["all_ys"] = plot_state["data"][plot_state["y_col"]].to_numpy()
        plot_state["all_zs"] = plot_state["data"][plot_state["z_col"]].to_numpy()
        plot_state["all_bo_vals"] = plot_state["data"][plot_state["bo_col"]].to_numpy()
        plot_state["sorted_indices"] = np.argsort(plot_state["all_bo_vals"])

        norm.vmin = float(np.min(plot_state["all_bo_vals"]))
        norm.vmax = float(np.max(plot_state["all_bo_vals"]))
        sample_plot.set_norm(norm)

        sample_plot._offsets3d = (
            plot_state["xs"], plot_state["ys"], plot_state["zs"])
        sample_plot.set_array(plot_state["bo_vals"])

        for artist in plot_state["cluster_artists"]:
            artist.remove()
        plot_state["cluster_artists"] = plot_cluster_molecule(
            ax,
            plot_state["cluster_symbols"],
            plot_state["cluster_coords"],
        )

        for artist in plot_state["sample_text_artists"]:
            artist.remove()
        plot_state["sample_text_artists"] = []
        for _, row in plot_state["sample"].iterrows():
            text_artist = ax.text(
                row[plot_state["x_col"]],
                row[plot_state["y_col"]],
                row[plot_state["z_col"]],
                f"energy={row[plot_state['bo_col']]:.6f}",
                fontsize=scaled_font_size(11),
                color="darkred",
            )
            plot_state["sample_text_artists"].append(text_artist)

        chosen_energies_text.set_text(
            f"Energies of initial points:\n{format_initial_energies(plot_state['bo_vals'])}"
        )
        combined_xyz_new = np.vstack(
            [
                plot_state["cluster_coords"],
                np.column_stack([
                    plot_state["all_xs"],
                    plot_state["all_ys"],
                    plot_state["all_zs"],
                ]),
            ]
        )
        set_axes_equal_3d(ax, combined_xyz_new)
        title_artist.set_text(GAME_TITLE)
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            fontsize=scaled_font_size(8),
            borderaxespad=0.0,
        )
        print(f"System: {system_state['name']}")
        print("Randomly selected 3 positions:")
        for i, row in plot_state["sample"].iterrows():
            print(
                f"{i + 1}. x={row[plot_state['x_col']]:.6f}, "
                f"y={row[plot_state['y_col']]:.6f}, "
                f"z={row[plot_state['z_col']]:.6f}, "
                f"energy={row[plot_state['bo_col']]}"
            )
        fig.canvas.draw_idle()

    def on_skip_system(_event):
        on_try_again(_event)

    skip_system_button.on_clicked(on_skip_system)

    def on_cursor_mode_change(label):
        mode_state["mode"] = label

    cursor_mode_selector.on_clicked(on_cursor_mode_change)

    def show_winner_overlay(title):
        if game_state["overlay_ax"] is not None:
            return

        overlay_ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], zorder=20)
        overlay_ax.set_facecolor((0, 0, 0, 0.65))
        overlay_ax.set_xticks([])
        overlay_ax.set_yticks([])
        overlay_ax.text(
            0.5,
            0.60,
            title,
            ha="center",
            va="center",
            fontsize=scaled_font_size(34),
            color="white",
            weight="bold",
        )

        try_again_ax = fig.add_axes([0.42, 0.46, 0.16, 0.08], zorder=21)
        try_again_button = Button(try_again_ax, "TRY AGAIN")
        try_again_button.label.set_fontsize(scaled_font_size(14))
        try_again_button.on_clicked(on_try_again)

        game_state["overlay_ax"] = overlay_ax
        game_state["try_again_ax"] = try_again_ax
        game_state["try_again_button"] = try_again_button
        fig.canvas.draw_idle()

    def check_winner_if_ready():
        if game_state["overlay_ax"] is not None:
            return
        if game_state["user_energy"] is None or game_state["ai_energy"] is None:
            return

        user_energy = float(game_state["user_energy"])
        ai_energy = float(game_state["ai_energy"])

        if user_energy < ai_energy:
            show_winner_overlay("YOU WIN! TERMINATORS LOSE")
        elif ai_energy < user_energy:
            show_winner_overlay("TERMINATOR WINS! HUMANITY IS DOOMED")
        else:
            show_winner_overlay("TIE! YOU GOT LUCKY MEATBAG")

    def on_reveal_all(_event):
        if game_state["overlay_ax"] is not None:
            return

        if reveal_state["shown"]:
            if reveal_state["all_points"] is not None:
                reveal_state["all_points"].remove()
                reveal_state["all_points"] = None
            if reveal_state["surface"] is not None:
                reveal_state["surface"].remove()
                reveal_state["surface"] = None

            reveal_state["shown"] = False
            reveal_button.label.set_text("Reveal all points")
            title_artist.set_text(GAME_TITLE)
            ax.legend(
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                fontsize=scaled_font_size(8),
                borderaxespad=0.0,
            )
            fig.canvas.draw_idle()
            return

        reveal_state["all_points"] = ax.scatter(
            plot_state["all_xs"],
            plot_state["all_ys"],
            plot_state["all_zs"],
            c=plot_state["all_bo_vals"],
            cmap="viridis",
            norm=norm,
            s=500,
            alpha=0.75,
            label="All energy points",
            zorder=3,
        )

        reveal_state["shown"] = True
        reveal_button.label.set_text("Hide all points")
        title_artist.set_text("Cluster + all energy points (same coordinates)")
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            fontsize=scaled_font_size(8),
            borderaxespad=0.0,
        )
        fig.canvas.draw_idle()

    reveal_button.on_clicked(on_reveal_all)

    best_guess_artist = {"artist": None, "shown": False}

    def pick_ai_guess_index():
        intelligence = int(intelligence_slider.val)
        top_fraction = 1.0 - (intelligence - 1) / 99.0
        candidate_count = max(
            1, int(np.ceil(top_fraction * len(plot_state["sorted_indices"]))))
        candidate_indices = plot_state["sorted_indices"][:candidate_count]
        chosen_idx = int(np.random.choice(candidate_indices))
        return chosen_idx, intelligence, candidate_count

    def on_show_best_guess(_event):
        if game_state["overlay_ax"] is not None:
            return

        if best_guess_artist["shown"]:
            if best_guess_artist["artist"] is not None:
                best_guess_artist["artist"].remove()
                best_guess_artist["artist"] = None
            best_guess_artist["shown"] = False
            best_guess_button.label.set_text("Show AI's best guess")
            ai_status_text.set_text("AI selected energy: -")
            game_state["ai_energy"] = None
            ax.legend(
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                fontsize=scaled_font_size(8),
                borderaxespad=0.0,
            )
            fig.canvas.draw_idle()
            return

        best_idx, intelligence, candidate_count = pick_ai_guess_index()
        best_x = plot_state["all_xs"][best_idx]
        best_y = plot_state["all_ys"][best_idx]
        best_z = plot_state["all_zs"][best_idx]
        best_energy = plot_state["all_bo_vals"][best_idx]

        best_guess_artist["artist"] = ax.scatter(
            [best_x],
            [best_y],
            [best_z],
            s=260,
            marker="*",
            color="gold",
            edgecolor="black",
            linewidth=1.2,
            zorder=12,
            label="AI best guess",
        )
        best_guess_artist["shown"] = True
        best_guess_button.label.set_text("Hide AI's best guess")
        print(
            f"AI best guess (intelligence={intelligence}, random from top {candidate_count}/{len(plot_state['sorted_indices'])}) -> "
            f"x={best_x:.6f}, y={best_y:.6f}, z={best_z:.6f}, energy={best_energy:.6f}"
        )
        game_state["ai_energy"] = float(best_energy)
        ai_status_text.set_text(
            f"AI selected energy: {best_energy:.6f} (intelligence={intelligence})"
        )
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            fontsize=scaled_font_size(8),
            borderaxespad=0.0,
        )
        check_winner_if_ready()
        fig.canvas.draw_idle()

    best_guess_button.on_clicked(on_show_best_guess)

    highlight = {"artist": None}
    chosen_energies_text = ax.text2D(
        -0.10,
        0.98,
        f"Energies of initial points:\n{format_initial_energies(plot_state['bo_vals'])}",
        transform=ax.transAxes,
        fontsize=scaled_font_size(16),
        va="top",
        ha="left",
        color="darkred",
    )
    selected_status_text = ax.text2D(
        0.5,
        0.03,
        "Your selected energy: -",
        transform=ax.transAxes,
        fontsize=scaled_font_size(14),
        ha="center",
        color="blue",
        weight="bold",
    )
    ai_status_text = ax.text2D(
        0.5,
        0.00,
        "AI selected energy: -",
        transform=ax.transAxes,
        fontsize=scaled_font_size(14),
        ha="center",
        color="darkgreen",
        weight="bold",
    )

    def on_click(event):
        if mode_state["mode"] != "Select":
            return

        if game_state["overlay_ax"] is not None:
            return

        if event.inaxes != ax:
            return

        x2, y2, _ = proj3d.proj_transform(
            plot_state["all_xs"],
            plot_state["all_ys"],
            plot_state["all_zs"],
            ax.get_proj(),
        )
        pts_2d = np.column_stack([x2, y2])
        pts_display = ax.transData.transform(pts_2d)

        click_display = np.array([event.x, event.y])
        dists = np.linalg.norm(pts_display - click_display, axis=1)
        idx = int(np.argmin(dists))

        cx = plot_state["all_xs"][idx]
        cy = plot_state["all_ys"][idx]
        cz = plot_state["all_zs"][idx]
        cenergy = plot_state["all_bo_vals"][idx]
        print(
            f"Closest point -> x={cx:.6f}, y={cy:.6f}, "
            f"z={cz:.6f}, energy={cenergy}, energy={cenergy}"
        )
        game_state["user_energy"] = float(cenergy)
        selected_status_text.set_text(f"Your selected energy: {cenergy:.6f}")

        if highlight["artist"] is not None:
            highlight["artist"].remove()

        highlight["artist"] = ax.scatter(
            [cx],
            [cy],
            [cz],
            s=140,
            color="blue",
            edgecolor="white",
            zorder=10,
        )
        check_winner_if_ready()
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.subplots_adjust(left=0.12, right=0.88, bottom=0.12, top=0.86)
    plt.show(block=True)


if __name__ == "__main__":
    main()

# %%
