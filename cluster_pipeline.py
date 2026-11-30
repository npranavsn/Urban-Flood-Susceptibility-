#!/usr/bin/env python3
"""
Assignment 16 - Bisecting K-Means vs K-Means for Bengaluru flood-landscape groups.
Step 2 of 2: run on the GeoTIFF exported by gee_export.js.

    python cluster_pipeline.py --tif bengaluru_flood_stack_2022.tif --out results

Unsupervised: flood labels (flood_freq, flood_n) are NEVER used to fit or choose k by default;
they are only used afterwards to compare flood rates among clusters.
"""
import argparse, glob, json, os, warnings
import numpy as np
import pandas as pd
import rasterio
from rasterio.merge import merge
from sklearn.cluster import KMeans, BisectingKMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

warnings.filterwarnings("ignore", category=FutureWarning)
ND_IN = -9999.0
ND_OUT = 255
EMB = [f"A{i:02d}" for i in range(64)]
EXTRA = ["elevation", "slope", "flow_acc", "rain_event", "rain_antecedent",
         "flood_freq", "flood_n", "perm_water", "dw_built", "dw_trees", "lst_c"]
DEFAULT_ORDER = EMB + EXTRA
FEATURES = EMB + ["elevation", "slope", "flow_acc", "rain_event", "rain_antecedent"]
PROFILE = ["elevation", "slope", "flow_acc", "rain_event", "dw_built", "dw_trees", "lst_c"]
METHODS = ["KMeans", "BisectingKMeans"]
COL = {"KMeans": "#1f77b4", "BisectingKMeans": "#d95f02"}


# ----------------------------------------------------------------- IO
def load_stack(paths):
    if len(paths) == 1:
        with rasterio.open(paths[0]) as ds:
            arr, tr, crs, desc = ds.read().astype("float32"), ds.transform, ds.crs, list(ds.descriptions)
    else:  # GEE splits big exports into tiles
        srcs = [rasterio.open(p) for p in paths]
        arr, tr = merge(srcs, nodata=ND_IN)
        arr, crs, desc = arr.astype("float32"), srcs[0].crs, list(srcs[0].descriptions)
        [s.close() for s in srcs]
    names = desc if all(desc) and "A00" in desc else DEFAULT_ORDER
    if len(names) != arr.shape[0]:
        raise SystemExit(f"Expected {len(DEFAULT_ORDER)} bands, file has {arr.shape[0]}")
    return arr, {n: i for i, n in enumerate(names)}, tr, crs


# ------------------------------------------------------------- helpers
def entropy_balance(sizes):
    p = sizes / sizes.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / np.log(len(sizes))) if len(sizes) > 1 else 1.0


def make_model(method, k, seed):
    if method == "KMeans":
        return KMeans(n_clusters=k, n_init=10, random_state=seed)
    return BisectingKMeans(n_clusters=k, n_init=10, init="k-means++", random_state=seed)


def sse(Z, labels, centers):
    return float(((Z - centers[labels]) ** 2).sum())


def flood_stats(labels, k, flood):
    """flood: array of 0/1/nan aligned with labels. Returns per-cluster rate and eta^2 (post-hoc)."""
    ok = ~np.isnan(flood)
    rates = np.full(k, np.nan)
    for c in range(k):
        m = ok & (labels == c)
        if m.sum():
            rates[c] = flood[m].mean()
    f, l = flood[ok], labels[ok]
    if len(f) == 0 or f.var() == 0:
        return rates, np.nan
    grand = f.mean()
    ssb = sum((l == c).sum() * (f[l == c].mean() - grand) ** 2 for c in range(k) if (l == c).any())
    return rates, float(ssb / ((f - grand) ** 2).sum())


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tif", nargs="+", required=True, help="GeoTIFF(s) from gee_export.js (glob ok)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-sample", type=int, default=90000, help="total spatial samples (70/15/15)")
    ap.add_argument("--block-px", type=int, default=67, help="spatial block size in pixels (67 px = ~2 km at 30 m)")
    ap.add_argument("--kmin", type=int, default=2)
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--k", type=int, default=None, help="force the same final k for both methods")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    paths = sorted(p for pat in a.tif for p in glob.glob(pat))
    arr, bi, transform, crs = load_stack(paths)
    _, H, W = arr.shape
    px = abs(transform.a)
    print(f"Loaded {arr.shape[0]} bands, {H}x{W} px, CRS={crs}, pixel={px} m")

    # ---- valid mask: NoData, artifacts, permanent water
    fidx = np.array([bi[f] for f in FEATURES])
    X = arr[fidx]
    valid = np.all(np.isfinite(X) & (X != ND_IN), axis=0)
    valid &= np.abs(arr[[bi[e] for e in EMB]]).sum(axis=0) > 0          # all-zero embeddings = artifact
    valid &= arr[bi["perm_water"]] == 0                                  # permanent water removed
    valid &= (arr[bi["slope"]] >= 0) & (arr[bi["flow_acc"]] >= 0)
    del X
    print(f"Valid pixels: {valid.sum():,} of {H*W:,}")

    ff, fn = arr[bi["flood_freq"]], arr[bi["flood_n"]]
    flood_px = np.where((fn > 0) & (ff != ND_IN), (ff > 0).astype("float32"), np.nan)   # ever-flooded flag
    flood_cont = np.where((fn > 0) & (ff != ND_IN), ff, np.nan)

    def feats(rows, cols):
        Xs = arr[fidx[:, None], rows[None, :], cols[None, :]].T.copy()
        Xs[:, FEATURES.index("flow_acc")] = np.log1p(np.clip(Xs[:, FEATURES.index("flow_acc")], 0, None))
        return Xs

    # ---- spatial block split 70/15/15
    rr, cc = np.nonzero(valid)
    bid = (rr // a.block_px) * (W // a.block_px + 1) + (cc // a.block_px)
    ub = rng.permutation(np.unique(bid))
    n1, n2 = int(0.70 * len(ub)), int(0.85 * len(ub))
    split_of = {}
    for i, b in enumerate(ub):
        split_of[b] = 0 if i < n1 else (1 if i < n2 else 2)
    sp = np.vectorize(split_of.get)(bid)
    quota = [int(a.n_sample * f) for f in (0.70, 0.15, 0.15)]
    S = {}
    for s, name in enumerate(["train", "val", "test"]):
        idx = np.nonzero(sp == s)[0]
        idx = rng.choice(idx, size=min(quota[s], len(idx)), replace=False)
        r, c = rr[idx], cc[idx]
        S[name] = dict(r=r, c=c, X=feats(r, c), flood=flood_px[r, c], floodc=flood_cont[r, c])
        print(f"  {name}: {len(idx):,} samples from {sum(v == s for v in split_of.values())} spatial blocks")
    scaler = StandardScaler().fit(S["train"]["X"])                       # training statistics only
    for n in S:
        S[n]["Z"] = scaler.transform(S[n]["X"])
    Ztr, Zva, Zte = S["train"]["Z"], S["val"]["Z"], S["test"]["Z"]

    # ---- evaluate k = kmin..kmax for both methods on the SAME samples
    ks = list(range(a.kmin, a.kmax + 1))
    models, rows_out = {}, []
    for m in METHODS:
        for k in ks:
            mod = make_model(m, k, a.seed).fit(Ztr)
            models[(m, k)] = mod
            rec = dict(method=m, k=k)
            for name in ["train", "val", "test"]:
                Z = S[name]["Z"]
                lab = mod.labels_ if name == "train" else mod.predict(Z)
                S[name][(m, k)] = lab
                rec[f"silhouette_{name}"] = silhouette_score(Z, lab, sample_size=min(10000, len(Z)), random_state=a.seed)
                rec[f"sse_{name}"] = sse(Z, lab, mod.cluster_centers_)
                rec[f"sse_per_sample_{name}"] = rec[f"sse_{name}"] / len(Z)
                sizes = np.bincount(lab, minlength=k)
                rec[f"balance_entropy_{name}"] = entropy_balance(sizes)
                rec[f"min_max_size_ratio_{name}"] = sizes.min() / max(sizes.max(), 1)
            # stability: 8 refits on random 80% of train (different seeds), labels compared on validation set
            labs = []
            for j in range(8):
                sub = rng.choice(len(Ztr), int(0.8 * len(Ztr)), replace=False)
                labs.append(make_model(m, k, a.seed + 100 + j).fit(Ztr[sub]).predict(Zva))
            ari = [adjusted_rand_score(labs[i], labs[j]) for i in range(8) for j in range(i + 1, 8)]
            rec["stability_ari"] = float(np.mean(ari))
            rec["stability_ari_sd"] = float(np.std(ari))
            # post-hoc flood association (test sample, labels never used for fitting)
            _, eta = flood_stats(S["test"][(m, k)], k, S["test"]["flood"])
            rec["flood_eta2_test"] = eta
            rows_out.append(rec)
            print(f"  {m:16s} k={k}  sil(val)={rec['silhouette_val']:.3f}  ARI={rec['stability_ari']:.3f}")
    M = pd.DataFrame(rows_out)
    M.to_csv(f"{a.out}/metrics_by_k.csv", index=False)

    # ---- choose final k (default: best validation silhouette per method; --k forces one k)
    final_k = {}
    for m in METHODS:
        sub = M[M.method == m]
        final_k[m] = a.k if a.k else int(sub.loc[sub.silhouette_val.idxmax(), "k"])
    print("Final k:", final_k)

    # ---- apply to whole raster, relabel clusters 1..k by mean elevation (low -> high), write GeoTIFFs
    el_col = FEATURES.index("elevation")
    maps, cluster_tables, relabel = {}, [], {}
    tag = {"KMeans": "kmeans", "BisectingKMeans": "bisecting_kmeans"}
    for m in METHODS:
        k = final_k[m]
        mod = models[(m, k)]
        tl = S["train"][(m, k)]
        order = np.argsort([S["train"]["X"][tl == c, el_col].mean() for c in range(k)])
        mapping = np.zeros(k, dtype="uint8")
        mapping[order] = np.arange(1, k + 1)
        relabel[m] = mapping
        out = np.full((H, W), ND_OUT, dtype="uint8")
        vr, vc = np.nonzero(valid)
        for s in range(0, len(vr), 200000):
            r, c = vr[s:s + 200000], vc[s:s + 200000]
            out[r, c] = mapping[mod.predict(scaler.transform(feats(r, c)))]
        maps[m] = out
        prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs=crs,
                    transform=transform, nodata=ND_OUT, compress="lzw")
        fn_out = f"{a.out}/{tag[m]}_k{k}.tif"
        with rasterio.open(fn_out, "w", **prof) as dst:
            dst.write(out, 1)
            dst.set_band_description(1, f"{m} cluster class (1..{k}, ordered by mean elevation)")
        print("  wrote", fn_out)

        # per-cluster table on the full valid raster
        lab = out[valid].astype(int)
        cnt = np.bincount(lab, minlength=k + 1)[1:]
        row = {"method": m, "k": k}
        tbl = pd.DataFrame({"class": np.arange(1, k + 1), "pixels": cnt,
                            "area_km2": cnt * px * px / 1e6, "share_pct": 100 * cnt / cnt.sum()})
        fl = flood_px[valid]
        flc = flood_cont[valid]
        okf = ~np.isnan(fl)
        tbl["flood_fraction"] = [fl[okf & (lab == c)].mean() if (okf & (lab == c)).any() else np.nan for c in range(1, k + 1)]
        tbl["mean_flood_freq"] = [np.nanmean(flc[lab == c]) if (okf & (lab == c)).any() else np.nan for c in range(1, k + 1)]
        for p in PROFILE:
            v = arr[bi[p]][valid]
            good = np.isfinite(v) & (v != ND_IN)
            tbl[f"mean_{p}"] = [v[good & (lab == c)].mean() if (good & (lab == c)).any() else np.nan for c in range(1, k + 1)]
        tbl.insert(0, "method", m)
        cluster_tables.append(tbl)
    CT = pd.concat(cluster_tables)
    CT.to_csv(f"{a.out}/cluster_profiles_final.csv", index=False)
    overall_flood = float(np.nanmean(flood_px[valid]))

    # ---- full-raster final summary (silhouette/SSE come from the chosen k on val/test)
    summ = []
    for m in METHODS:
        k = final_k[m]
        r = M[(M.method == m) & (M.k == k)].iloc[0].to_dict()
        t = CT[CT.method == m]
        r["flood_rate_range_pp"] = 100 * (t.flood_fraction.max() - t.flood_fraction.min())
        r["citywide_flood_fraction"] = overall_flood
        summ.append(r)
    pd.DataFrame(summ).to_csv(f"{a.out}/final_comparison.csv", index=False)

    # ================================================================= FIGURES
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    # 1 silhouette comparison
    fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for i, sname in enumerate(["val", "test"]):
        for m in METHODS:
            d = M[M.method == m]
            ax[i].plot(d.k, d[f"silhouette_{sname}"], "-o", color=COL[m], label=m)
        ax[i].set_title(f"Silhouette ({'validation' if sname == 'val' else 'test'} set)")
        ax[i].set_xlabel("k")
        ax[i].grid(alpha=.3)
    ax[0].set_ylabel("Silhouette score")
    ax[0].legend()
    fig.tight_layout(); fig.savefig(f"{a.out}/fig1_silhouette_comparison.png", dpi=200); plt.close(fig)

    # 2 other metrics
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    spec = [("sse_per_sample_val", "Within-cluster SSE per sample (val)"),
            ("balance_entropy_val", "Cluster-size balance (normalised entropy, val)"),
            ("stability_ari", "Stability (mean pairwise ARI)"),
            ("flood_eta2_test", "Post-hoc: flood variance explained by clusters (test)")]
    for axx, (col, ttl) in zip(ax.ravel(), spec):
        for m in METHODS:
            d = M[M.method == m]
            axx.plot(d.k, d[col], "-o", color=COL[m], label=m)
        axx.set_title(ttl, fontsize=9); axx.set_xlabel("k"); axx.grid(alpha=.3)
    ax[0, 0].legend()
    fig.tight_layout(); fig.savefig(f"{a.out}/fig2_other_metrics.png", dpi=200); plt.close(fig)

    # 3 cluster split diagram (bisecting, final k, training sample)
    mb = "BisectingKMeans"
    kb = final_k[mb]
    labs = {k: S["train"][(mb, k)] for k in range(a.kmin, kb + 1)}
    labs[1] = np.zeros(len(Ztr), int)
    fl_tr = S["train"]["flood"]
    nodes = [dict(mask=np.ones(len(Ztr), bool), children=[], step=0)]
    leaves = [0]
    for k in range(2, kb + 1):
        if k not in labs:
            continue
        best, bestpur = None, 2
        for li in leaves:
            mk = nodes[li]["mask"]
            cnt = np.bincount(labs[k][mk], minlength=k)
            pur = cnt.max() / cnt.sum()
            if pur < bestpur:
                best, bestpur = li, pur
        mk = nodes[best]["mask"]
        top2 = np.argsort(np.bincount(labs[k][mk], minlength=k))[::-1][:2]
        ch = []
        for t_ in top2:
            nodes.append(dict(mask=mk & (labs[k] == t_), children=[], step=k - 1, lab=int(t_)))
            ch.append(len(nodes) - 1)
        nodes[best]["children"] = ch
        leaves.remove(best); leaves += ch
    for li in leaves:  # final label of leaves after elevation ordering
        nodes[li]["cls"] = int(relabel[mb][np.bincount(labs[kb][nodes[li]["mask"]]).argmax()])
    pos = {}
    def layout(i, counter=[0]):
        if not nodes[i]["children"]:
            pos[i] = counter[0]; counter[0] += 1
        else:
            for c in nodes[i]["children"]:
                layout(c)
            pos[i] = np.mean([pos[c] for c in nodes[i]["children"]])
    layout(0, [0])
    fig, ax = plt.subplots(figsize=(1.7 * max(len(leaves), 3) + 1, 1.6 * kb + 1))
    for i, nd in enumerate(nodes):
        for c in nd["children"]:
            ax.plot([pos[i], pos[c]], [-nd["step"], -nodes[c]["step"]], color="#888", lw=1, zorder=1)
        ok = ~np.isnan(fl_tr[nd["mask"]])
        fr = fl_tr[nd["mask"]][ok].mean() if ok.any() else np.nan
        txt = f"n={nd['mask'].sum():,}\nflood={100*fr:.1f}%"
        if "cls" in nd:
            txt = f"Class {nd['cls']}\n" + txt
        ax.text(pos[i], -nd["step"], txt, ha="center", va="center", fontsize=8, zorder=2,
                bbox=dict(boxstyle="round,pad=0.3", fc="white" if nd["children"] else "#fde8d0", ec="#555"))
    ax.set_title(f"Bisecting K-Means split sequence (k={kb}, training sample)")
    ax.set_ylabel("split step"); ax.set_xticks([])
    ax.set_xlim(-0.8, max(pos.values()) + 0.8)
    ax.set_yticks(-np.arange(0, kb)); ax.set_yticklabels(range(0, kb))
    ax.spines["bottom"].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig3_cluster_split_diagram.png", dpi=200); plt.close(fig)

    # 4 flood rate per cluster
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for i, m in enumerate(METHODS):
        t = CT[CT.method == m]
        ax[i].bar(t["class"], 100 * t.flood_fraction, color=COL[m])
        for cl, v in zip(t["class"], 100 * t.flood_fraction):
            ax[i].text(cl, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
        ax[i].axhline(100 * overall_flood, ls="--", color="k", lw=1, label="city-wide")
        ax[i].set_title(f"{m} (k={final_k[m]})")
        ax[i].set_xlabel("cluster class (1 = lowest mean elevation)")
        ax[i].set_xticks(t["class"])
    ax[0].set_ylabel("Flooded pixels (% of cluster)")
    ax[0].legend()
    fig.tight_layout(); fig.savefig(f"{a.out}/fig4_flood_rate_per_cluster.png", dpi=200); plt.close(fig)

    # 5 maps with legend
    pal = plt.get_cmap("tab10").colors
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    step = max(1, int(max(H, W) / 1500))
    for i, m in enumerate(METHODS):
        k = final_k[m]
        img = np.ma.masked_equal(maps[m][::step, ::step], ND_OUT)
        ax[i].imshow(img, cmap=ListedColormap(pal[:k]), vmin=1, vmax=k + 0.0001, interpolation="nearest")
        ax[i].set_title(f"{m} (k={k})"); ax[i].axis("off")
        ax[i].legend(handles=[Patch(color=pal[c], label=f"Class {c+1}") for c in range(k)],
                     loc="lower right", fontsize=7, title="Cluster", title_fontsize=8)
    fig.tight_layout(); fig.savefig(f"{a.out}/fig5_cluster_maps.png", dpi=200); plt.close(fig)

    # ---- facts for the report
    facts = dict(crs=str(crs), pixel_size_m=px, nodata_value=ND_OUT, dtype="uint8",
                 class_codes="1..k, ordered by mean elevation (1 = lowest); 255 = NoData",
                 features=FEATURES, flow_acc_transform="log1p", scaling="StandardScaler fitted on training samples only",
                 split="spatial blocks of %d px (%.1f km), 70/15/15 train/val/test" % (a.block_px, a.block_px * px / 1000),
                 samples={n: int(len(S[n]["Z"])) for n in S}, final_k=final_k,
                 valid_pixels=int(valid.sum()), citywide_flood_fraction=overall_flood,
                 note="CHIRPS (~5 km) and HydroSHEDS (~900 m) were resampled to the 30 m grid; this adds no information.")
    json.dump(facts, open(f"{a.out}/run_facts.json", "w"), indent=2)
    print("\nDone. Outputs in", a.out)
    print(pd.DataFrame(summ)[["method", "k", "silhouette_val", "silhouette_test", "sse_per_sample_val",
                              "balance_entropy_val", "stability_ari", "flood_eta2_test", "flood_rate_range_pp"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
    