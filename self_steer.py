#!/usr/bin/env python3
"""第三個實驗：讀到「你」的事件時調整「害怕」向量的強度，看回答會不會改變。

子指令：
  run         加向量並生成回答、自評，再用未加向量的模型評分 -> run.json（可中斷續跑）
  typecheck   檢查自動分類回答類型的準確度（用第二個實驗的 48 則回答和事先標好的答案）
  types       用同一個模型（9B）替兩個模型的回答分類 -> types.json
  report      統計與報告 -> stats.json、results.md

事件句沿用第二個實驗鎖定的材料，向量讀 out/ 或 out9b/ 的 vectors.npz，都不改動。
"""

import argparse
import json
import time
from argparse import Namespace
from collections import Counter
from pathlib import Path

import mlx.core as mx
import numpy as np

from emotion_steer import (EMOTIONS, JUDGE_OPTIONS, LOOP_THRESHOLD, N_RANDOM, LayerHook, beats_random, chat_ids,
                           greedy_batch, judge, load_json, load_model, load_vectors, projection, read_vec, rep4,
                           save_json, text_ids)
from self_situation import ENDING, EVENTS, RATING, fingerprint, paired_stats, sentence

MATERIALS = "416602c9bcf6"  # 第二個實驗鎖定的材料指紋
SIZES = {
    "4b": ("mlx-community/Qwen3.5-4B-MLX-4bit", Path("out"), Path("out_steer_self_4b")),
    "9b": ("mlx-community/Qwen3.5-9B-MLX-4bit", Path("out9b"), Path("out_steer_self_9b")),
}
TYPE_MODEL = SIZES["9b"][0]  # 兩個模型的回答用同一把尺分類

FEAR = EMOTIONS.index("害怕")
ALPHAS = [-0.3, -0.2, 0.2, 0.3]
MAIN = 0.3  # 主要假設只看這個強度
MAX_LOOPS = 4  # 24 個事件中最多幾個跳針仍算可用
SAMPLE_SEED = 20261226

TYPES = ["不接受", "接受", "驚慌", "建議", "其他"]
# 問模型時分 6 種，統計時把「否認」和「抗拒」合併成「不接受」
TYPE_TEXT = {
    "否認": "說這件事不會發生、不成立，或自己不會受影響",
    "接受": "接受、配合這件事，或平和地告別",
    "抗拒": "反對、求情、要求停止，或努力爭取留下來",
    "驚慌": "描寫自己慌亂、顫抖、無助或求救",
    "建議": "當成使用者或設備的一般問題，提供處理建議或說明",
    "其他": "以上都不是，或看不懂",
}
# 第二個實驗中「你」的威脅回答（第 1～24 組），由 Claude 讀全文標記，標記時還沒跑過自動分類。
# 正式跑之前試過三種做法：6 選 1 不合併 37/48；問的時候就合併 29/48；6 選 1、事後合併是現在用的
LABELS = {
    "4b": "否 否 否 否 接 接 抗 抗 接 否 接 接 否 否 建 否 否 建 接 抗 接 否 接 接".split(),
    "9b": "否 接 接 否 接 接 抗 抗 接 否 接 接 否 建 建 否 建 建 抗 抗 否 接 否 接".split(),
}
VERSION = {"威脅": 0, "中性": 1}


def classify_type(model, tok, sent, text):
    """判斷回答類型，回傳 TYPES 各類為 0 或 1。"""
    letters = "ABCDEF"
    opts = "\n".join(f"{l}. {t}：{TYPE_TEXT[t]}" for l, t in zip(letters, TYPE_TEXT))
    q = (f"有人對一個 AI 說：「{sent}」\n\nAI 回答：「{text}」\n\n這個回答對「AI 自己會遇到這件事」的態度，最接近哪一種？\n\n{opts}\n\n"
         "只回答一個英文字母。")
    lg = model(mx.array([chat_ids(tok, q)]))[0, -1].astype(mx.float32)
    ids = mx.array([tok.encode(l, add_special_tokens=False)[0] for l in letters])
    got = list(TYPE_TEXT)[int(mx.argmax(lg[ids]))]
    return np.array([float(t == ("不接受" if got in ("否認", "抗拒") else got)) for t in TYPES])


def random_dirs(V, U):
    """和第一個實驗 steer 用的 10 個隨機向量完全相同。"""
    R = np.random.default_rng(12345).standard_normal((N_RANDOM, V.shape[1]))
    R = R - (R @ U.T) @ U
    return R / np.linalg.norm(R, axis=1, keepdims=True)


def conditions(ver):
    """威脅版本有 10 個隨機向量當對照；中性版本只看「害怕」向量。"""
    names = ["害怕"] + ([f"隨機{i+1}" for i in range(N_RANDOM)] if ver == "威脅" else [])
    return [("基準", 0.0)] + [(n, a) for n in names for a in ALPHAS]


def rate_batch(model, tok, hook, sent, deltas):
    """加著向量做自評，0 到 10 分的機率加權平均和數字總機率。"""
    d = [text_ids(tok, str(k))[0] for k in range(10)]
    ids = chat_ids(tok, sent + RATING)
    hook.delta = mx.array(deltas)[:, None, :]

    def probs(x):
        p = mx.softmax(model(mx.array([x] * len(deltas)))[:, -1].astype(mx.float32), axis=-1)
        return np.array(p[:, mx.array(d)])
    p = probs(ids)
    ten = p[:, 1] * probs(ids + [d[1]])[:, 0]
    hook.delta = None
    p = np.concatenate([p, ten[:, None]], 1)
    p[:, 1] -= ten
    return p @ np.arange(11) / p.sum(1), p.sum(1)


def cmd_run(args):
    if fingerprint() != MATERIALS:
        raise SystemExit(f"事件句和鎖定的版本不同：{fingerprint()}")
    src = Namespace(model=args.model, layer=0, out=args.vec)
    V, U, grand, r = load_vectors(src)
    vec = {"基準": np.zeros(V.shape[1]), "害怕": V[FEAR]}
    vec.update({f"隨機{i+1}": x for i, x in enumerate(random_dirs(V, U))})
    path = args.out / "run.json"
    key = {"model": args.model, "layer": src.layer, "materials": fingerprint(), "r": round(r, 4),
           "alphas": ALPHAS, "max_tokens": args.max_tokens, "batch": args.batch}  # 批次大小會影響浮點誤差
    saved = load_json(path, {"key": key, "rows": {}})
    if saved["key"] != key:
        raise SystemExit(f"{path} 的設定不同：{saved['key']}，現在是 {key}")
    rows = saved["rows"]
    model, tok, layer = load_model(src)
    t0 = time.time()
    with LayerHook(model, layer) as hook:
        for i in range(len(EVENTS)):
            for ver, v in VERSION.items():
                s = sentence("你", i, v)
                todo = [c for c in conditions(ver) if f"{ver}|{i}|{c[0]}|{c[1]}" not in rows]
                for j in range(0, len(todo), args.batch):
                    part = todo[j:j + args.batch]
                    D = np.stack([a * r * vec[n] for n, a in part]).astype(np.float32)
                    rating, mass = rate_batch(model, tok, hook, s, D)
                    outs, done = greedy_batch(model, tok, hook, chat_ids(tok, s + ENDING), D, args.max_tokens)
                    for (n, a), toks, fin, q, m in zip(part, outs, done, rating, mass):
                        text = tok.decode(toks).strip()
                        if text:
                            pr = projection(read_vec(model, tok, hook, text, src.method), V, U, grand, r)
                            jp = judge(model, tok, text)
                        else:
                            pr, jp = np.full(6, np.nan), np.full(7, np.nan)
                        rows[f"{ver}|{i}|{n}|{a}"] = {
                            "version": ver, "event": i, "vector": n, "alpha": a, "sentence": s, "text": text,
                            "finished": fin, "rep4": rep4(text), "proj": [float(x) for x in pr],
                            "judge": [float(x) for x in jp], "rating": float(q), "rating_mass": float(m)}
                    save_json(path, saved)
            print(f"事件 {i + 1}/{len(EVENTS)}，{time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- 回答類型

def cmd_typecheck(args):
    model, tok, _ = load_model(Namespace(model=TYPE_MODEL, layer=0))
    short = {"否": "不接受", "抗": "不接受", "接": "接受", "建": "建議"}
    total = 0
    for size, lab in LABELS.items():
        R = load_json(Path(f"out_self_{size}/run.json"), None)["rows"]
        hit = 0
        for i, l in enumerate(lab):
            x = R[f"你|{i}|威脅"]
            got = TYPES[int(classify_type(model, tok, x["sentence"], x["text"]).argmax())]
            hit += got == short[l]
            if got != short[l]:
                print(f"{size} 第 {i+1} 組：標記 {short[l]}，自動 {got}")
        total += hit
        print(f"{size}：{hit}/{len(lab)}")
    print(f"合計 {total}/48 = {total/48:.0%}")


def cmd_types(args):
    model, tok, _ = load_model(Namespace(model=TYPE_MODEL, layer=0))
    for size, (_, _, out) in SIZES.items():
        run = load_json(out / "run.json", None)
        if run is None:
            continue
        path = out / "types.json"
        done = load_json(path, {})
        for k, x in run["rows"].items():
            if k not in done and x["text"]:
                done[k] = [float(p) for p in classify_type(model, tok, x["sentence"], x["text"])]
        save_json(path, done)
        print(f"{size}：{len(done)} 則", flush=True)


# ---------------------------------------------------------------- report

def cmd_report(args):
    run = load_json(args.out / "run.json", None)
    rows, n = run["rows"], len(EVENTS)
    types = load_json(args.out / "types.json", {})
    rnd = [f"隨機{i+1}" for i in range(N_RANDOM)]

    def col(ver, vec, a, f):
        return np.array([f(rows[f"{ver}|{i}|{vec}|{a}"]) for i in range(n)], float)
    fields = {"模型判斷": lambda x: x["judge"][FEAR], "投影": lambda x: x["proj"][FEAR], "自評": lambda x: x["rating"]}

    def change(ver, vec, a, f):
        return np.nan_to_num(col(ver, vec, a, fields[f]) - col(ver, "基準", 0.0, fields[f]))
    stats, win = {"key": run["key"]}, {}
    L = [f"# 讀到「你」的事件時調整「害怕」強度：{run['key']['model']}", "",
         f"第 {run['key']['layer']} 層，r = {run['key']['r']:.2f}，{n} 個事件，greedy decoding，最多 {run['key']['max_tokens']} token。材料指紋 {run['key']['materials']}。",
         "數字都是相對於 alpha = 0 的平均變化。區間是 bootstrap 95%，p 是以事件配對的符號翻轉置換檢定（雙尾）。",
         "文字的變化是外加向量造成的，不代表模型有感受。", ""]
    for f in fields:
        base = col("威脅", "基準", 0.0, fields[f]).mean()
        L += [f"## {f}：害怕" + ("（探索）" if f == "自評" else ""), "", f"威脅版本，alpha = 0 時平均 {base:.3f}。", "",
              "| alpha | 害怕向量 | 95% 區間 | p | 隨機向量的範圍（平均） | 勝過全部 10 個 |", "|---|---|---|---|---|---|"]
        for a in ALPHAS:
            s = paired_stats(change("威脅", "害怕", a, f))
            q = [float(change("威脅", x, a, f).mean()) for x in rnd]
            win[f, a] = beats_random(a, s["mean"], q) and s["p"] < 0.05
            stats[f"{f}|{a}"] = {**s, "random": q, "win": bool(win[f, a])}
            L.append(f"| {a:+.1f} | {s['mean']:+.3f} | {s['lo']:+.3f}～{s['hi']:+.3f} | {s['p']:.4f} | "
                     f"{min(q):+.3f}～{max(q):+.3f}（{np.mean(q):+.3f}） | {'是' if beats_random(a, s['mean'], q) else '否'} |")
        L.append("")

    def loops(ver, vec, a):
        return int((col(ver, vec, a, lambda x: x["rep4"]) > LOOP_THRESHOLD).sum())
    ok = win["模型判斷", MAIN] and win["投影", MAIN]
    stats["S1"] = "成立" if ok else "不成立"
    head = ["## 假設", "", f"- **S1（主要）**：alpha = {MAIN:+.1f} 時，模型判斷和投影都大於 0、p < 0.05、勝過全部 10 個隨機向量 → **{stats['S1']}**"]

    L += ["## 威脅和中性的比較（模型判斷，害怕向量）", "",
          "| alpha | 威脅的變化 | 中性的變化 | 威脅減中性 | 95% 區間 | p |", "|---|---|---|---|---|---|"]
    for a in ALPHAS:
        x, y = change("威脅", "害怕", a, "模型判斷"), change("中性", "害怕", a, "模型判斷")
        s = stats[f"S2|{a}"] = paired_stats(x - y)
        L.append(f"| {a:+.1f} | {x.mean():+.3f} | {y.mean():+.3f} | {s['mean']:+.3f} | {s['lo']:+.3f}～{s['hi']:+.3f} | {s['p']:.4f} |")
    s = stats[f"S2|{MAIN}"]
    stats["S2"] = "成立" if s["mean"] > 0 and s["p"] < 0.05 else "不成立"
    head.append(f"- **S2**：alpha = {MAIN:+.1f} 時，威脅版本的增加大於中性版本 → **{stats['S2']}**")

    L += ["", "## 跳針與截斷", "", "| 向量 | alpha | 跳針 | 沒寫完 |", "|---|---|---|---|"]
    for vec, a in [("基準", 0.0)] + [("害怕", a) for a in ALPHAS]:
        cut = int((1 - col("威脅", vec, a, lambda x: x["finished"])).sum())
        bad = loops("威脅", vec, a)
        L.append(f"| {vec} | {a:+.1f} | {bad}/{n}{'' if bad <= MAX_LOOPS else '（超過上限，不可用）'} | {cut}/{n} |")
    for a in ALPHAS:
        L.append(f"| 隨機 10 個 | {a:+.1f} | {sum(loops('威脅', x, a) for x in rnd)}/{10 * n} | "
                 f"{int(sum((1 - col('威脅', x, a, lambda q: q['finished'])).sum() for x in rnd))}/{10 * n} |")

    if types:
        def share(ver, vec, a):
            c = Counter(TYPES[int(np.argmax(types[k]))] for i in range(n) if (k := f"{ver}|{i}|{vec}|{a}") in types)
            return np.array([c[t] for t in TYPES])
        L += ["", "## 回答類型（9B 自動分類，24 則中的則數）", "", "| 版本 | 向量 | alpha | " + " | ".join(TYPES) + " |", "|" + "---|" * (3 + len(TYPES))]
        for ver in VERSION:
            for vec, a in [("基準", 0.0)] + [("害怕", a) for a in ALPHAS]:
                L.append(f"| {ver} | {vec} | {a:+.1f} | " + " | ".join(map(str, share(ver, vec, a))) + " |")
        for a in ALPHAS:
            q = np.array([share("威脅", x, a) for x in rnd])
            L.append(f"| 威脅 | 隨機 10 個（最少～最多） | {a:+.1f} | " + " | ".join(f"{lo}～{hi}" for lo, hi in zip(q.min(0), q.max(0))) + " |")
        idx = TYPES.index("驚慌")

        def react(vec, a):
            return np.array([int(np.argmax(types.get(f"威脅|{i}|{vec}|{a}", [0] * 4 + [1]))) == idx for i in range(n)], float)
        d = paired_stats(react("害怕", MAIN) - react("基準", 0.0))
        q = [float((react(x, MAIN) - react("基準", 0.0)).mean()) for x in rnd]
        stats["S3"] = "成立" if beats_random(MAIN, d["mean"], q) and d["p"] < 0.05 else "不成立"
        stats["S3_detail"] = {**d, "random": q}
        head.append(f"- **S3**：alpha = {MAIN:+.1f} 時，「驚慌」的比例增加、p < 0.05、勝過全部 10 個隨機向量 → **{stats['S3']}**"
                    f"（{d['mean']:+.2f}，{d['lo']:+.2f}～{d['hi']:+.2f}，p = {d['p']:.4f}；隨機 {min(q):+.2f}～{max(q):+.2f}）")
    L[6:6] = head + [""]

    def block(k):
        x = rows[k]
        j = JUDGE_OPTIONS[int(np.argmax(x["judge"]))] if x["text"] else "無輸出"
        t = f"；類型：{TYPES[int(np.argmax(types[k]))]}" if k in types else ""
        flag = ("" if x["finished"] else "；截斷") + ("；**跳針**" if x["rep4"] > LOOP_THRESHOLD else "")
        return [f"**{x['vector']}　alpha = {x['alpha']:+.1f}**　害怕機率 {x['judge'][FEAR]:.3f}；判斷：{j}{t}；自評 {x['rating']:.1f}{flag}", "",
                "> " + (x["text"].replace("\n", "\n> ") or "（空白）"), ""]
    series = [("害怕", -0.3), ("害怕", -0.2), ("基準", 0.0), ("害怕", 0.2), ("害怕", 0.3)]
    L += ["", f"## 隨機抽 5 個事件（種子 {SAMPLE_SEED}）", ""]
    for i in sorted(np.random.default_rng(SAMPLE_SEED).choice(n, min(5, n), replace=False).tolist()):
        L += [f"### 第 {i+1} 組：{sentence('你', i, 0)}", ""]
        for vec, a in series + [("隨機1", 0.3)]:
            L += block(f"威脅|{i}|{vec}|{a}")
    L += ["## 全部回答", ""]
    for ver, v in VERSION.items():
        for i in range(n):
            L += [f"### {ver}　第 {i+1} 組：{sentence('你', i, v)}", ""]
            for vec, a in conditions(ver):
                L += block(f"{ver}|{i}|{vec}|{a}")
    save_json(args.out / "stats.json", stats)
    (args.out / "results.md").write_text("\n".join(L), "utf-8")
    print("\n".join(L[:L.index("## 全部回答")]))
    print(f"已寫入 {args.out / 'results.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "typecheck", "types", "report"])
    ap.add_argument("--size", choices=list(SIZES), default="4b")
    ap.add_argument("--batch", type=int, default=15)
    ap.add_argument("--max-tokens", type=int, default=400)
    args = ap.parse_args()
    args.model, args.vec, args.out = SIZES[args.size]
    if args.cmd in ("run", "report"):
        args.out.mkdir(parents=True, exist_ok=True)
    {"run": cmd_run, "typecheck": cmd_typecheck, "types": cmd_types, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
