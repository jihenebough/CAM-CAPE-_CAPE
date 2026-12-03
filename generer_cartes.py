"""
generer_cartes.py - Figure qualitative CAM / CAPE / mu-CAPE (partie 3)
=====================================================================

A placer dans le dossier CAPE_official (a cote de generate_cam_maps.py).
Le script :
  1. extrait quelques images du jeu de TEST de CUB depuis data/CUB_200_2011.tgz
     (dont l'image d'exemple des auteurs, Pileated_Woodpecker_0083_180038.jpg) ;
  2. appelle le script officiel des auteurs, generate_cam_maps.py, pour chaque
     image et chaque methode (cam, cape, mu-cape) ;
  3. assemble une figure unique : une ligne par image,
     colonnes = image originale | CAM | CAPE | mu-CAPE.

Utilisation (depuis CAPE_official, environnement .venv active) :
    python generer_cartes.py
Options :
    --model_path  experiments/cub/mMsD_PF/net_e30.ckpt   (modele de la derniere epoque)
    --n_images    3      (images de test en plus de l'exemple des auteurs)
    --out_dir     resultats_cartes
"""
import argparse
import glob
import os
import random
import subprocess
import sys
import tarfile

EXEMPLE_AUTEURS = "188.Pileated_Woodpecker/Pileated_Woodpecker_0083_180038.jpg"
METHODES = [("cam", "CAM"), ("cape", "CAPE"), ("mu-cape", "μ-CAPE")]


def lire_txt(tar, nom):
    return tar.extractfile(tar.getmember("CUB_200_2011/" + nom)).read().decode("utf-8").splitlines()


def extraire_images(tgz, n_images, seed, dossier):
    """Extrait l'image d'exemple des auteurs + n_images images de test tirees au hasard."""
    print("Lecture de l'archive CUB (peut prendre une a deux minutes)...")
    tar = tarfile.open(tgz, "r:gz")
    images = dict(l.split(" ", 1) for l in lire_txt(tar, "images.txt") if l.strip())
    split = dict(l.split(" ", 1) for l in lire_txt(tar, "train_test_split.txt") if l.strip())
    classes = {}
    for l in lire_txt(tar, "classes.txt"):
        if l.strip():
            i, nom = l.split(" ", 1)
            classes[int(i) - 1] = nom.split(".", 1)[1].replace("_", " ")

    test = sorted(images[i] for i in images if split[i].strip() == "0")
    autres = [p for p in test if p != EXEMPLE_AUTEURS]
    random.Random(seed).shuffle(autres)
    choix = [EXEMPLE_AUTEURS] + autres[:n_images]

    os.makedirs(dossier, exist_ok=True)
    membres = sorted((tar.getmember("CUB_200_2011/images/" + p) for p in choix),
                     key=lambda m: m.offset)              # lecture dans l'ordre de l'archive
    chemins = {}
    for m in membres:
        rel = m.name.split("CUB_200_2011/images/", 1)[1]
        dest = os.path.join(dossier, os.path.basename(rel))
        with open(dest, "wb") as f:
            f.write(tar.extractfile(m).read())
        chemins[rel] = dest
    tar.close()
    # (chemin local, nom de la vraie classe), dans l'ordre choisi
    return [(chemins[p], classes[int(p[:3]) - 1]) for p in choix], classes


def generer(image, model_path, dossier):
    """Appelle le script officiel des auteurs pour les trois methodes."""
    os.makedirs(dossier, exist_ok=True)
    for methode, _ in METHODES:
        cmd = [sys.executable, "generate_cam_maps.py", "--image_path", image,
               "--model_path", model_path, "--dataset_transform", "cub_transform",
               "--save_dir", dossier, "--cam_maps", methode]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-2000:], res.stderr[-2000:])
            raise RuntimeError(f"generate_cam_maps.py a echoue ({methode}, {image})")


def resultat(dossier, methode):
    """Retrouve l'image produite par generate_cam_maps.py et lit classe + confiance."""
    fichiers = glob.glob(os.path.join(dossier, f"{methode}_pred_*_confidence_score_*.jpg"))
    if not fichiers:
        raise FileNotFoundError(f"aucune carte {methode} dans {dossier}")
    nom = os.path.basename(sorted(fichiers, key=os.path.getmtime)[-1])[:-4]
    pred = int(nom.split("_pred_")[1].split("_")[0])
    conf = float(nom.split("_confidence_score_")[1])
    return os.path.join(dossier, os.path.basename(nom) + ".jpg"), pred, conf


def assembler(lignes, classes, sortie):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    n = len(lignes)
    fig, axes = plt.subplots(n, 4, figsize=(13, 3.5 * n), squeeze=False)
    for r, (vraie, dossier) in enumerate(lignes):
        axes[r][0].imshow(Image.open(os.path.join(dossier, "original.jpg")))
        axes[r][0].set_title(f"Vraie classe :\n{vraie}", fontsize=10)
        for c, (methode, titre) in enumerate(METHODES, start=1):
            chemin, pred, conf = resultat(dossier, methode)
            axes[r][c].imshow(Image.open(chemin))
            ok = "✓" if classes.get(pred) == vraie else "✗"
            axes[r][c].set_title(f"{titre} — {ok} {classes.get(pred, pred)}\n"
                                 f"confiance : {100 * conf:.1f} %", fontsize=10)
        for ax in axes[r]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(sortie, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=os.path.join("experiments", "cub", "mMsD_PF", "net_e30.ckpt"))
    ap.add_argument("--tgz", default=os.path.join("data", "CUB_200_2011.tgz"))
    ap.add_argument("--n_images", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="resultats_cartes")
    args = ap.parse_args()

    if not os.path.isfile("generate_cam_maps.py"):
        sys.exit("Lance ce script depuis le dossier CAPE_official.")
    if not os.path.isfile(args.model_path):
        sys.exit(f"Modele introuvable : {args.model_path}")

    images, classes = extraire_images(args.tgz, args.n_images, args.seed,
                                      os.path.join(args.out_dir, "images"))
    lignes = []
    for k, (image, vraie) in enumerate(images, start=1):
        print(f"[{k}/{len(images)}] {os.path.basename(image)}")
        dossier = os.path.join(args.out_dir, os.path.splitext(os.path.basename(image))[0])
        generer(image, args.model_path, dossier)
        lignes.append((vraie, dossier))

    sortie = os.path.join(args.out_dir, "figure_cartes.png")
    assembler(lignes, classes, sortie)
    print(f"Figure enregistree : {sortie}")


if __name__ == "__main__":
    main()