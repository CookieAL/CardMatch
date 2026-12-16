import matplotlib.pyplot as plt
from PIL import ImageDraw

from .catalog import thumbnail
from .colab_knn import Index
from .common import file_hash, read_json
from .features import extract
from .genetic import FULL


def overlay(image, mask=FULL):
    canvas = image.resize((320,448)).convert("RGB")
    draw = ImageDraw.Draw(canvas,"RGBA")
    for i,bit in enumerate(mask):
        x, y = i%4*80, i//4*112
        draw.rectangle((x,y,x+79,y+111), outline=(255,255,255,240),
                       fill=(12,130,95,55) if bit=="1" else (0,0,0,165), width=2)
        draw.rectangle((x+2,y+2,x+37,y+18),fill=(0,0,0,215))
        draw.text((x+4,y+3),f"R{i//4+1}C{i%4+1}",fill="white")
    return canvas.convert("RGB")


class Demo:
    def __init__(self,pack,device=None):
        self.directory, self.meta, rows, x, scaler = pack
        self.index = Index(x,rows,1,device,scaler)
        self.masks = {"Baseline KNN":FULL}
        pointer = self.directory/"demo_selection.json"
        if pointer.exists():
            selection = read_json(pointer)
            run = self.directory/"experiments"/selection["run"]
            winner = read_json(run/"winner.json")
            info = read_json(run/"run_info.json")
            if (file_hash(run/"winner.json") != selection["winner_hash"] or
                info["catalog"] != self.meta["fingerprint"] or info["fingerprint"] != winner["fingerprint"]):
                raise ValueError("Mask demo tidak cocok dengan katalog.")
            title = "GA-KNN" if info["k"]==1 else "GA-KNN (mask supervised, lookup k=1)"
            self.masks[title] = winner["mask"]

    def identify(self,image):
        x = extract(image).astype("float32")[None,:]
        results = []
        for method,mask in self.masks.items():
            labels, matched, _, distances = self.index.predict(x,mask)
            row = self.index.rows[matched[0]]
            results.append(dict(method=method,game=labels[0].split("::",1)[0],id=labels[0],
                                name=row["card_name"] or "Nama tidak tersedia",level=row["identity_level"],
                                distance=float(distances[0,0]),row=row))
        return results

    def show(self,image,title="Demo"):
        results = self.identify(image)
        fig,axes = plt.subplots(1,len(results)+1,figsize=(4*(len(results)+1),5))
        axes[0].imshow(image)
        axes[0].set_title(title)
        for ax,res in zip(axes[1:],results):
            ax.imshow(thumbnail(self.directory,res["row"]))
            ax.set_title(res["method"])
            print(res["method"],"|",res["game"],"|",res["name"],"|",res["id"],
                  "| tingkat:",res["level"],"| jarak:",res["distance"])
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        from IPython.display import display
        display(fig)
        plt.close(fig)

