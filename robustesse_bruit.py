import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

METHODES = [("cam", "CAM"), ("cape", "CAPE"), ("mu", "μ-CAPE")]


# ---------------------------------------------------------------------------
# Modele et donnees : exactement comme dans le code officiel
# ---------------------------------------------------------------------------
def charger_modele(model_path, device):
    from models.model import Net
    opts = {"network": "resnet50", "pretrained": True, "num_class": 200,
            "cls_cols_dict": {"orig": 200, "cape": 200}}
    model = Net(opts)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    return model.to(device).eval()


def charger_test(data_path, image_size, max_images):
    import datasets
    from configs import transforms
    _, val_transform = transforms.cub_transform(image_size)
    test = datasets.CUB200(root=data_path, train=False, transform=val_transform)
    if max_images and max_images < len(test):
        idx = np.random.RandomState(0).choice(len(test), max_images, replace=False)
        test = Subset(test, sorted(idx.tolist()))
    return test, transforms.mean, transforms.std


def sorties(model, x):
    out = model(x)
    return {
        "p_orig": out["orig"]["outcome"].softmax(dim=1),   # probabilites du classifieur d'origine
        "p_cape": out["cape"]["outcome"],                  # probabilites de CAPE
        "cam": F.relu(out["orig"]["weighted_contribution"]),
        "cape": out["cape"]["weighted_contribution"],
        "mu": out["cape"]["logcampe_clip0"],
    }


def bruiter(x, sigma, mean, std, gen):
    """Ajoute un bruit gaussien dans l'espace des pixels [0, 1]."""
    if sigma == 0:
        return x
    m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    pixels = x * s + m                                     # on revient aux pixels [0, 1]
    bruit = torch.randn(x.shape, generator=gen, device=x.device) * sigma
    pixels = (pixels + bruit).clamp(0, 1)
    return (pixels - m) / s                                # meme normalisation que les auteurs


def cartes_classe(out, methode, classes):
    """Carte 14 x 14 de chaque image pour la classe indiquee."""
    idx = torch.arange(classes.shape[0], device=classes.device)
    return out[methode][idx, classes]


# ---------------------------------------------------------------------------
# Mesures de stabilite
# ---------------------------------------------------------------------------
def pearson(a, b):
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / den) if den > 0 else 1.0


def intersection_topk(a, b, k):
    return len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k])) / k


# ---------------------------------------------------------------------------
@torch.no_grad()
def experience(model, test, mean, std, sigmas, batch_size, k, seed, device):
    loader = DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=0)
    res = {s: {"ok_orig": 0, "ok_cape": 0, "same_orig": 0, "same_cape": 0,
               **{f"pe_{m}": [] for m, _ in METHODES},
               **{f"tk_{m}": [] for m, _ in METHODES}} for s in sigmas}
    n = 0
    for b, (x, y) in enumerate(loader):
        x, y = x.to(device), y.long().to(device)
        propre = sorties(model, x)
        c_orig = propre["p_orig"].argmax(1)                # classe predite sur l'image propre
        c_cape = propre["p_cape"].argmax(1)
        classe = {"cam": c_orig, "cape": c_cape, "mu": c_cape}
        ref = {m: cartes_classe(propre, m, classe[m]).flatten(1).cpu().numpy() for m, _ in METHODES}

        for i, sigma in enumerate(sigmas):
            gen = torch.Generator(device=device).manual_seed(seed + 1000 * i + b)
            out = propre if sigma == 0 else sorties(model, bruiter(x, sigma, mean, std, gen))
            p_orig, p_cape = out["p_orig"].argmax(1), out["p_cape"].argmax(1)
            r = res[sigma]
            r["ok_orig"] += int((p_orig == y).sum())
            r["ok_cape"] += int((p_cape == y).sum())
            r["same_orig"] += int((p_orig == c_orig).sum())
            r["same_cape"] += int((p_cape == c_cape).sum())
            for m, _ in METHODES:
                bruitee = cartes_classe(out, m, classe[m]).flatten(1).cpu().numpy()
                for a, bb in zip(ref[m], bruitee):
                    r[f"pe_{m}"].append(pearson(a, bb))
                    r[f"tk_{m}"].append(intersection_topk(a, bb, k))
        n += x.shape[0]
        print(f"\r{n}/{len(test)} images", end="", flush=True)
    print()

    lignes = []
    for sigma in sigmas:
        r = res[sigma]
        ligne = {"sigma": sigma,
                 "acc_orig": 100 * r["ok_orig"] / n, "acc_cape": 100 * r["ok_cape"] / n,
                 "pred_inchangee_orig": 100 * r["same_orig"] / n,
                 "pred_inchangee_cape": 100 * r["same_cape"] / n}
        for m, _ in METHODES:
            ligne[f"pearson_{m}"] = float(np.mean(r[f"pe_{m}"]))
            ligne[f"topk_{m}"] = float(np.mean(r[f"tk_{m}"]))
        lignes.append(ligne)
    return lignes, n


# ---------------------------------------------------------------------------
# Sorties : tableau, CSV, courbes, exemple visuel
# ---------------------------------------------------------------------------
def ecrire_tableaux(lignes, n, k, dossier):
    with open(os.path.join(dossier, "resultats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0].keys()))
        w.writeheader()
        w.writerows(lignes)

    t = [f"Jeu de test CUB-200-2011 : {n} images\n",
         "Classification",
         "| σ | Accuracy origine | Accuracy CAPE | Prédiction inchangée (origine) | Prédiction inchangée (CAPE) |",
         "|---|---|---|---|---|"]
    for l in lignes:
        t.append(f"| {l['sigma']:g} | {l['acc_orig']:.2f} % | {l['acc_cape']:.2f} % | "
                 f"{l['pred_inchangee_orig']:.1f} % | {l['pred_inchangee_cape']:.1f} % |")
    t += ["", f"Stabilité des explications (corrélation de Pearson / intersection top-{k})",
          "| σ | CAM | CAPE | μ-CAPE |", "|---|---|---|---|"]
    for l in lignes:
        t.append(f"| {l['sigma']:g} | " + " | ".join(
            f"{l[f'pearson_{m}']:.3f} / {l[f'topk_{m}']:.3f}" for m, _ in METHODES) + " |")
    texte = "\n".join(t)
    with open(os.path.join(dossier, "tableau.md"), "w", encoding="utf-8") as f:
        f.write(texte + "\n")
    print(texte)


def tracer_courbes(lignes, k, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bleu, orange, aqua, gris = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
    s = [l["sigma"] for l in lignes]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panneaux = [
        (axes[0], "Accuracy (%)", [("acc_orig", "Classifieur d'origine", gris, "--"),
                                    ("acc_cape", "CAPE", bleu, "-")]),
        (axes[1], "Corrélation de Pearson", [("pearson_cam", "CAM", gris, "--"),
                                              ("pearson_cape", "CAPE", bleu, "-"),
                                              ("pearson_mu", "μ-CAPE", orange, "-")]),
        (axes[2], f"Intersection top-{k}", [("topk_cam", "CAM", gris, "--"),
                                             ("topk_cape", "CAPE", bleu, "-"),
                                             ("topk_mu", "μ-CAPE", orange, "-")]),
    ]
    for ax, titre, series in panneaux:
        for cle, nom, couleur, style in series:
            ax.plot(s, [l[cle] for l in lignes], color=couleur, linestyle=style,
                    linewidth=2, marker="o", markersize=6, label=nom)
        ax.set_title(titre, fontsize=11)
        ax.set_xlabel("Écart-type du bruit σ")
        ax.set_xticks(s)
        ax.grid(axis="y", color="#e5e4e0", linewidth=0.8)
        for cote in ("top", "right"):
            ax.spines[cote].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)


@torch.no_grad()
def exemple_visuel(model, test, mean, std, sigmas, seed, device, chemin, index):
    """Une image : lignes = methodes, colonnes = niveaux de bruit (carte de la classe propre)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, _ = test[index]
    x = x.unsqueeze(0).to(device)
    propre = sorties(model, x)
    classe = {"cam": propre["p_orig"].argmax(1), "cape": propre["p_cape"].argmax(1)}
    classe["mu"] = classe["cape"]

    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    fig, axes = plt.subplots(len(METHODES) + 1, len(sigmas), figsize=(3 * len(sigmas), 3 * (len(METHODES) + 1)))
    for j, sigma in enumerate(sigmas):
        gen = torch.Generator(device=device).manual_seed(seed + 1000 * j)
        xb = bruiter(x, sigma, mean, std, gen)
        out = propre if sigma == 0 else sorties(model, xb)
        img = (xb[0].cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()
        axes[0][j].imshow(img)
        axes[0][j].set_title("Image propre" if sigma == 0 else f"σ = {sigma:g}", fontsize=11)
        for i, (meth, nom) in enumerate(METHODES, start=1):
            carte = cartes_classe(out, meth, classe[meth]).unsqueeze(1)
            carte = F.interpolate(carte, size=img.shape[:2], mode="bicubic", align_corners=True)[0, 0]
            carte = (carte - carte.min()) / (carte.max() - carte.min() + 1e-10)
            axes[i][j].imshow(img)
            axes[i][j].imshow(carte.cpu().numpy(), cmap="jet", alpha=0.5, vmin=0, vmax=1)
            if j == 0:
                axes[i][j].set_ylabel(nom, fontsize=12)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(chemin, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--data_path", default="./data")
    ap.add_argument("--sigmas", nargs="+", type=float, default=[0, 0.05, 0.1, 0.2])
    ap.add_argument("--max_images", type=int, default=0, help="0 = tout le jeu de test")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--image_size", type=int, default=448)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--exemple_index", type=int, default=0, help="image du jeu de test pour l'exemple visuel")
    ap.add_argument("--out_dir", default="resultats_bruit")
    args = ap.parse_args()

    if 0 not in args.sigmas:
        args.sigmas = [0.0] + args.sigmas                  # la reference propre est toujours incluse
    args.sigmas = sorted(args.sigmas)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Calcul sur : {device}")

    model = charger_modele(args.model_path, device)
    test, mean, std = charger_test(args.data_path, args.image_size, args.max_images)
    lignes, n = experience(model, test, mean, std, args.sigmas, args.batch_size,
                           args.topk, args.seed, device)
    ecrire_tableaux(lignes, n, args.topk, args.out_dir)
    tracer_courbes(lignes, args.topk, os.path.join(args.out_dir, "courbes.png"))
    exemple_visuel(model, test, mean, std, args.sigmas, args.seed, device,
                   os.path.join(args.out_dir, "exemple_cartes.png"), args.exemple_index)
    print(f"Resultats enregistres dans {args.out_dir}")


if __name__ == "__main__":
    main()