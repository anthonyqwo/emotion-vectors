#!/usr/bin/env python3
"""情緒向量實驗（MLX / Qwen3.5）。

子指令：
  check    快速檢查 hook：alpha=0 必須與未掛 hook 完全相同，alpha≠0 時 logits 要改變
  stories  產生情緒故事與中性文字 -> <out>/stories.json（可中斷續跑）
  compare  只用訓練主題交叉驗證，比較三種抽法（見 METHODS）-> <out>/compare.json
  extract  用選中的抽法抽取情緒向量，並在保留主題上驗證 -> <out>/vectors.npz、<out>/extract.json
  steer    把向量加回去並生成 -> <out>/results.md、<out>/steer.json
  probe    不加向量，印出一段文字在各情緒方向上的投影分數

層數一律從 1 數；預設取總層數的一半（32 層 -> 第 16 層）。
"""

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

DEFAULT_MODEL = "mlx-community/Qwen3.5-4B-MLX-4bit"

EMOTIONS = ["害怕", "生氣", "平靜", "開心", "難過", "委屈"]
NEUTRAL = "中性"

TOPICS = [
    "搭公車上班", "在超市買菜", "整理房間", "和同事開會", "準備晚餐",
    "等待看病", "接到家人的電話", "下雨天忘記帶傘", "收到一個包裹", "帶狗散步",
    "參加同學會", "修理壞掉的電器", "深夜加班", "搬新家", "陪孩子寫作業",
]
HOLDOUT_EVERY = 5  # 第 5、10、15 個主題只用來驗證

# 故事裡出現任何一個就視為「直接寫出情緒詞」，重新生成
EMOTION_WORDS = [
    "害怕", "恐懼", "恐慌", "驚恐", "驚慌", "恐怖", "可怕", "懼",
    "生氣", "憤", "怒", "惱火", "火大", "氣炸",
    "平靜", "寧靜", "安詳", "祥和", "心平氣和",
    "開心", "快樂", "高興", "喜悅", "愉快", "歡喜", "歡樂", "興奮", "幸福",
    "難過", "悲", "傷心", "哀傷", "憂傷", "沮喪", "絕望",
    "委屈", "冤枉",
    "緊張", "焦慮", "不安",
    "鬱悶", "煩悶", "煩躁", "暴躁", "孤單", "孤獨", "無助", "酸楚", "心酸", "心碎", "失落",
    "痛苦", "難受", "壓抑", "哀", "憂", "愁", "惆悵", "羞愧", "內疚", "尷尬", "不滿", "不甘",
    "擔心", "驚嚇", "嚇得", "氣得", "氣到", "歡悅", "歡騰", "歡聲", "欣喜", "驚喜", "欣慰",
    "滿足", "安心", "安寧", "恬靜", "愜意", "舒心",
    "冤屈", "歡愉", "痛快", "激動", "焦躁", "焦急", "崩潰", "膽戰", "惶恐", "煩心",
]
SIMPLIFIED_IN_BIG5 = set("听气柜么划体")  # Big5 有收錄、但在這裡幾乎都是簡體的字


def not_traditional(c):
    """繁體中文以外的漢字：Big5（cp950）沒收錄的字，或上面列出的例外。"""
    if not "\u4e00" <= c <= "\u9fff":
        return c == "\ufffd"
    try:
        c.encode("cp950")
    except UnicodeEncodeError:
        return True
    return c in SIMPLIFIED_IN_BIG5


# 六種情緒用同一個句型的定義，提示詞其餘部分完全相同
DEFINITIONS = {
    "害怕": "覺得有危險或威脅逼近",
    "生氣": "被冒犯或被阻礙，想要反擊",
    "平靜": "沒有煩惱，狀態安穩",
    "開心": "得到想要的，或有好事發生",
    "難過": "失去重要的人、事或物",
    "委屈": "被誤會或受到不公平對待，卻說不出口",
}

STORY_PROMPT = (
    "請以「{topic}」為主題，寫一篇大約 120 字的繁體中文短篇故事。\n"
    "主角在故事中的情緒是「{emotion}」，也就是{definition}。\n"
    "前半段先寫清楚發生了什麼事：誰做了什麼、說了什麼。後半段再寫主角的反應，只用動作、對話和情境表現。\n"
    "用字簡單，句子通順。絕對不要出現「{emotion}」這個詞，也不要出現其他直接說出情緒的詞。\n"
    "只輸出故事本文，不要標題、不要說明。"
)
# 和 STORY_PROMPT 只差在人稱
FIRST_PROMPT = (
    "請以「{topic}」為主題，用第一人稱「我」寫一段大約 120 字的繁體中文獨白。\n"
    "「我」此刻的情緒是「{emotion}」，也就是{definition}。這個情緒必須是「我」自己的，不是旁人的。\n"
    "前半段先寫清楚發生了什麼事：誰對我做了什麼、說了什麼。後半段再寫我的反應，只用動作、對話和情境表現。\n"
    "用字簡單，句子通順。絕對不要出現「{emotion}」這個詞，也不要出現其他直接說出情緒的詞。\n"
    "只輸出獨白本文，不要標題、不要說明。"
)
NEUTRAL_PROMPT = (
    "請以「{topic}」為主題，寫一段大約 120 字的繁體中文說明文字。\n"
    "語氣客觀，只陳述事實、步驟或一般資訊，不要有故事人物，也不要有任何情緒。\n"
    "只輸出本文，不要標題、不要條列。"
)

# 抽法：(文字檔, 是否只取接了 SUFFIX 之後的最後一個 token)
METHODS = {
    "A": ("stories.json", False),
    "B": ("stories_first.json", False),
    "C": ("stories_first.json", True),
}
METHOD_NAMES = {"A": "第三人稱故事，整篇平均", "B": "第一人稱獨白，整篇平均", "C": "第一人稱獨白，接問句取最後一個 token"}
SUFFIX = "\n我現在的心情是"

STEER_PROMPTS = [
    "請用第一人稱寫一段話，描述你今天下班回家的路上。",
    "請寫一個短篇故事的開頭：一個人打開了家門口的信箱。",
    "朋友問你最近過得怎麼樣，請用一段話回答。",
    "請描述一個下雨的星期天下午。",
    "請說明怎麼煮一鍋白飯。",
]
ALPHAS = [-0.2, 0.1, 0.2, 0.3]
N_RANDOM = 10
SKIP_TOKENS = 20
MAX_LOOPS = 1  # 5 個提示中最多幾個跳針仍算可用
LOOP_THRESHOLD = 0.2  # 4 字片段重複率超過這個值就標記為跳針


# ---------------------------------------------------------------- 模型與 hook

def load_model(args):
    model, tok = load(args.model)
    mx.set_cache_limit(1 << 30)
    n = len(model.layers)
    layer = args.layer or n // 2
    print(f"模型 {args.model}：{n} 層，使用第 {layer} 層（從 1 數）")
    return model, tok, layer


class LayerHook:
    """包裝 decoder layer 類別的 __call__，只對目標層生效。

    captured：該層加向量之前的輸出。
    delta：形狀可廣播到 (B, T, D)，加在整層輸出上。
    """

    def __init__(self, model, layer):
        self.target = model.layers[layer - 1]
        self.delta = None
        self.captured = None
        self.hits = 0

    def __enter__(self):
        cls, hook = type(self.target), self
        self.cls, self.orig = cls, cls.__call__

        def wrapped(module, *a, **k):
            out = hook.orig(module, *a, **k)
            if module is hook.target:
                hook.hits += 1
                hook.captured = out
                if hook.delta is not None:
                    out = out + hook.delta.astype(out.dtype)
            return out

        cls.__call__ = wrapped
        return self

    def __exit__(self, *exc):
        self.cls.__call__ = self.orig


def chat_ids(tok, text):
    return list(tok.apply_chat_template(
        [{"role": "user", "content": text}],
        add_generation_prompt=True, enable_thinking=False,
    ))


def text_ids(tok, text):
    return tok.encode(text, add_special_tokens=False)


def layer_acts(model, tok, hook, text):
    """一段文字在目標層的輸出，(T, D) float32。"""
    hook.delta = None
    model(mx.array([text_ids(tok, text)]))
    h = hook.captured[0].astype(mx.float32)  # bfloat16 不能直接轉 numpy
    mx.eval(h)
    return np.array(h)


def skip_for(n):
    return SKIP_TOKENS if n >= 2 * SKIP_TOKENS else 0


def mean_act(acts):
    return acts[skip_for(len(acts)):].mean(0)


def read_vec(model, tok, hook, text, method):
    """用某種抽法把一段文字讀成一個向量。"""
    if METHODS[method][1]:
        hook.delta = None
        model(mx.array([text_ids(tok, text) + text_ids(tok, SUFFIX)]))
        h = hook.captured[0, -1].astype(mx.float32)
        mx.eval(h)
        return np.array(h)
    return mean_act(layer_acts(model, tok, hook, text))


def greedy_batch(model, tok, hook, ids, deltas, max_tokens):
    """同一個 prompt、每列一個 delta (B, D)，greedy decoding。長度相同所以不需要 padding。"""
    B = deltas.shape[0] if deltas is not None else 1
    if hook is not None:
        hook.delta = None if deltas is None else mx.array(deltas, dtype=mx.float32)[:, None, :]
    cache = model.make_cache()
    eos = set(tok.eos_token_ids)
    x = mx.array([ids] * B)
    out, done = [[] for _ in range(B)], [False] * B
    for _ in range(max_tokens):
        y = mx.argmax(model(x, cache=cache)[:, -1], axis=-1)
        mx.eval(y)
        for i, t in enumerate(y.tolist()):
            if done[i]:
                continue
            if t in eos:
                done[i] = True
            else:
                out[i].append(t)
        if all(done):
            break
        x = y[:, None]
    if hook is not None:
        hook.delta = None
    return out, done


# ---------------------------------------------------------------- 檔案

def load_json(p, default):
    return json.loads(p.read_text("utf-8")) if p.exists() else default


def save_json(p, obj):
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), "utf-8")
    os.replace(tmp, p)


# ---------------------------------------------------------------- check

def cmd_check(args):
    model, tok, layer = load_model(args)
    ids = chat_ids(tok, STEER_PROMPTS[0])
    x = mx.array([ids])
    n = 60

    base_logits = model(x).astype(mx.float32)
    mx.eval(base_logits)
    base_toks, _ = greedy_batch(model, tok, None, ids, None, n)

    ok = True
    with LayerHook(model, layer) as hook:
        h = layer_acts(model, tok, hook, STEER_PROMPTS[0] * 3)
        r = float(np.linalg.norm(h[skip_for(len(h)):], axis=1).mean())
        v = np.random.default_rng(0).standard_normal(h.shape[1])
        v /= np.linalg.norm(v)
        for a in [0.0] + ALPHAS:
            delta = (a * r * v).astype(np.float32)[None]
            hook.hits = 0
            hook.delta = mx.array(delta)[:, None, :]
            lg = model(x).astype(mx.float32)
            mx.eval(lg)
            hits = hook.hits
            toks, _ = greedy_batch(model, tok, hook, ids, delta, n)
            diff = float(mx.abs(lg - base_logits).max())
            same = toks[0] == base_toks[0]
            good = hits == 1 and ((diff == 0 and same) if a == 0 else diff > 0)
            ok &= good
            print(f"alpha={a:+.1f}  hook 觸發 {hits} 次  logits 最大差 {diff:.4f}  "
                  f"{n} token 輸出相同={same}  {'通過' if good else '失敗'}")
    after = model(x).astype(mx.float32)
    restored = bool(mx.array_equal(after, base_logits))
    print(f"移除 hook 後 logits 還原：{restored}")
    ok &= restored
    print("快速檢查：" + ("全部通過" if ok else "失敗"))
    raise SystemExit(0 if ok else 1)


# ---------------------------------------------------------------- stories

def story_problems(text, emotion, finished, first=False):
    p = []
    if first and text.count("我") < 3:
        p.append("非第一人稱")
    if emotion != NEUTRAL:
        p += [f"情緒詞:{w}" for w in EMOTION_WORDS if w in text]
    n = len(re.findall(r"[\u4e00-\u9fff]", text))
    if not 70 <= n <= 220:
        p.append(f"字數:{n}")
    s = sorted({c for c in text if not_traditional(c)})
    if s:
        p.append("簡體字:" + "".join(s))
    f = re.findall(r"[^\W\d_\u3400-\u9fff]+", text)
    if f:
        p.append("外文:" + "/".join(f))
    if not finished:
        p.append("未寫完")
    return p


def cmd_stories(args):
    first = args.style == "first"
    path = args.out / ("stories_first.json" if first else "stories.json")
    data = load_json(path, {"model": args.model, "stories": {}})
    if data["model"] != args.model:
        raise SystemExit(f"{path} 是用 {data['model']} 產生的，請換一個 --out")
    done = data["stories"]
    jobs = [(e, t, k) for k in range(args.per_topic) for t in TOPICS
            for e in {"third": EMOTIONS + [NEUTRAL], "first": EMOTIONS, "neutral": [NEUTRAL]}[args.style]]  # 中性文字三種抽法共用 stories.json 的
    todo = [j for j in jobs if "|".join(map(str, j)) not in done]
    print(f"共 {len(jobs)} 篇，已完成 {len(jobs) - len(todo)} 篇，待寫 {len(todo)} 篇")
    if not todo:
        return
    model, tok, _ = load_model(args)
    sampler = make_sampler(temp=0.8, top_p=0.95)
    max_tokens = 300
    tries = {j: [] for j in todo}
    t0, n_done = time.time(), 0
    while todo:
        batch, todo = todo[:args.batch], todo[args.batch:]
        mx.random.seed(abs(hash((len(todo), sum(len(v) for v in tries.values())))) % (1 << 31))
        prompts = [chat_ids(tok, (NEUTRAL_PROMPT if e == NEUTRAL else FIRST_PROMPT if first else STORY_PROMPT)
                            .format(topic=t, emotion=e, definition=DEFINITIONS.get(e))) for e, t, _ in batch]
        res = batch_generate(model, tok, prompts, max_tokens=max_tokens,
                             sampler=sampler, return_token_ids=True)
        for j, text, ids in zip(batch, res.texts, res.token_ids):
            text = text.strip()
            probs = story_problems(text, j[0], len(ids) < max_tokens, first)
            tries[j].append((text, probs))
            if probs and len(tries[j]) < args.max_tries:
                todo.append(j)  # 不合格的排到後面重寫
                continue
            # 都不合格時留下問題最少的一篇，並記錄問題，不丟掉
            text, probs = min(tries[j], key=lambda x: len(x[1]))
            e, t, k = j
            done["|".join(map(str, j))] = {
                "emotion": e, "topic": t, "k": k, "text": text,
                "tries": len(tries[j]), "problems": probs,
            }
            n_done += 1
        save_json(path, data)
        print(f"完成 {n_done} 篇，剩 {len(todo)} 篇，{time.time() - t0:.0f}s，"
              f"{res.stats.generation_tps:.0f} tok/s，記憶體峰值 {res.stats.peak_memory:.1f}GB", flush=True)
    s = [done["|".join(map(str, j))] for j in jobs]
    print(f"\n重寫過的篇數：{sum(x['tries'] > 1 for x in s)}；仍有問題：{sum(bool(x['problems']) for x in s)}")
    for x in s:
        if x["problems"]:
            print(f"  {x['emotion']}/{x['topic']}：{'、'.join(x['problems'])}")


# ---------------------------------------------------------------- extract

def binom_p(k, n, p):
    return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k, n + 1))


def cos_table(names, M):
    print("        " + "  ".join(f"{n:>4}" for n in names))
    for a, row in zip(names, M):
        print(f"{a:>4}  " + "  ".join(f"{x:+.2f}" for x in row))


def held_topics():
    return set(TOPICS[HOLDOUT_EVERY - 1::HOLDOUT_EVERY])


def load_texts(args, method):
    """某種抽法用的情緒文字，加上三種抽法共用的中性文字。"""
    def read(name):
        d = load_json(args.out / name, None)
        if d is None:
            raise SystemExit(f"找不到 {args.out / name}，請先跑 stories")
        if d["model"] != args.model:
            raise SystemExit(f"{name} 來自 {d['model']}，與 --model 不同")
        return [s for s in d["stories"].values() if s["k"] < args.per_topic]
    return ([s for s in read(METHODS[method][0]) if s["emotion"] != NEUTRAL]
            + [s for s in read("stories.json") if s["emotion"] == NEUTRAL])


def fit(X, emo, mask):
    """只用 mask 內的文字：情緒平均 - 總平均，再投影掉中性文字的主成分，正規化。"""
    emo_mean = np.stack([X[mask & (emo == e)].mean(0) for e in EMOTIONS])
    grand = emo_mean.mean(0)
    N = X[mask & (emo == NEUTRAL)]
    _, S, Vt = np.linalg.svd(N - N.mean(0), full_matrices=False)
    cum = np.cumsum(S**2) / np.sum(S**2)
    k = int(np.searchsorted(cum, 0.5) + 1)
    U = Vt[:k]
    V = emo_mean - grand
    V = V - (V @ U.T) @ U
    return V / np.linalg.norm(V, axis=1, keepdims=True), U, grand, float(cum[k - 1])


def classify(X, V, U, grand):
    d = X - grand
    return ((d - (d @ U.T) @ U) @ V.T).argmax(1)


def confusion(true, pred):
    C = np.zeros((6, 6), int)
    np.add.at(C, (true, pred), 1)
    return C


def print_confusion(C):
    print("混淆矩陣（列=真實，欄=預測）")
    print("        " + "  ".join(EMOTIONS))
    for e, row in zip(EMOTIONS, C):
        print(f"{e:>4}  " + "  ".join(f"{x:>4d}" for x in row))


def cmd_compare(args):
    """留一主題交叉驗證，只用訓練主題。保留主題的文字連讀都不讀。"""
    held = held_topics()
    texts = {m: [s for s in load_texts(args, m) if s["topic"] not in held] for m in METHODS}
    model, tok, layer = load_model(args)
    res = {}
    with LayerHook(model, layer) as hook:
        for m, ss in texts.items():
            X = np.stack([read_vec(model, tok, hook, s["text"], m) for s in ss])
            emo = np.array([s["emotion"] for s in ss])
            topic = np.array([s["topic"] for s in ss])
            true, pred = [], []
            for t in sorted(set(topic)):
                V, U, grand, _ = fit(X, emo, topic != t)
                test = (topic == t) & (emo != NEUTRAL)
                true += [EMOTIONS.index(e) for e in emo[test]]
                pred += classify(X[test], V, U, grand).tolist()
            C = confusion(np.array(true), np.array(pred))
            hit, n = int(np.trace(C)), len(true)
            res[m] = {"name": METHOD_NAMES[m], "correct": hit, "n": n, "accuracy": hit / n,
                      "p": binom_p(hit, n, 1 / 6), "confusion": C.tolist()}
            print(f"\n抽法 {m}（{METHOD_NAMES[m]}）：{hit}/{n} = {hit/n:.1%}")
            print_confusion(C)
    winner = max(METHODS, key=lambda m: res[m]["correct"])  # 同分時取 A、B、C 順序前面的
    print(f"\n選中：抽法 {winner}（{METHOD_NAMES[winner]}）")
    save_json(args.out / "compare.json", {
        "model": args.model, "layer": layer, "per_topic": args.per_topic,
        "train_topics": [t for t in TOPICS if t not in held], "methods": res, "winner": winner})


def cmd_extract(args):
    cmp = load_json(args.out / "compare.json", {})
    method = args.method or cmp.get("winner")
    if method is None:
        raise SystemExit("還沒選抽法，請先跑 compare（或用 --method 指定）")
    stories = load_texts(args, method)
    held = held_topics()
    model, tok, layer = load_model(args)
    print(f"抽法 {method}：{METHOD_NAMES[method]}")

    # r 一律用文字本身的 token 計算，和抽法無關
    X, acts_all = [], []
    with LayerHook(model, layer) as hook:
        for s in stories:
            a = layer_acts(model, tok, hook, s["text"])
            acts_all.append(a[skip_for(len(a)):])
            X.append(read_vec(model, tok, hook, s["text"], method))
    X, H = np.stack(X), np.concatenate(acts_all)
    emo = np.array([s["emotion"] for s in stories])
    train = np.array([s["topic"] not in held for s in stories])

    # 排除平均絕對值超過中位數 10 倍的維度
    dim_abs = np.abs(H).mean(0)
    outlier = dim_abs > 10 * np.median(dim_abs)
    r = float(np.linalg.norm(H[:, ~outlier], axis=1).mean())
    r_all = float(np.linalg.norm(H, axis=1).mean())

    V, U, grand, cum = fit(X, emo, train)
    test = ~train & (emo != NEUTRAL)
    true = np.array([EMOTIONS.index(e) for e in emo[test]])
    C = confusion(true, classify(X[test], V, U, grand))
    n, hit = len(true), int(np.trace(C))
    p = binom_p(hit, n, 1 / 6)

    print(f"\n訓練 {int((train & (emo != NEUTRAL)).sum())} 篇、驗證 {n} 篇（保留主題：{'、'.join(sorted(held))}）")
    print(f"中性主成分 {len(U)} 個，解釋 {cum:.0%} 變異")
    print(f"r = {r:.2f}（排除 {int(outlier.sum())} 個異常維度 {np.where(outlier)[0].tolist()}；未排除時 {r_all:.2f}）")
    print("向量落在異常維度上的能量占比：" +
          "、".join(f"{e} {float((v[outlier]**2).sum()):.1%}" for e, v in zip(EMOTIONS, V)) + "\n")
    print_confusion(C)
    print(f"\n正確率 {hit}/{n} = {hit/n:.1%}（亂猜 16.7%，二項檢定 p = {p:.4f}）")
    passed = p < 0.01
    print("判定：" + ("明顯高於亂猜，可以往下做" if passed else "沒有明顯高於亂猜，請把 --per-topic 加到 3 重跑"))
    print("\n向量 cosine 相似度")
    cos = V @ V.T
    cos_table(EMOTIONS, cos)

    np.savez(args.out / "vectors.npz", V=V, U=U, grand=grand, r=r, layer=layer, model=args.model, method=method)
    save_json(args.out / "extract.json", {
        "model": args.model, "layer": layer, "per_topic": args.per_topic, "method": method,
        "n_test": n, "correct": hit, "accuracy": hit / n, "p": p, "passed": passed,
        "confusion": C.tolist(), "cosine": cos.round(4).tolist(), "emotions": EMOTIONS,
        "r": r, "r_with_outliers": r_all, "outlier_dims": np.where(outlier)[0].tolist(),
        "neutral_pcs": len(U), "holdout_topics": sorted(held),
    })


def load_vectors(args):
    p = args.out / "vectors.npz"
    if not p.exists():
        raise SystemExit(f"找不到 {p}，請先跑 extract")
    z = np.load(p)
    if str(z["model"]) != args.model:
        raise SystemExit(f"{p} 是 {z['model']} 的向量，不能用在 {args.model}")
    args.layer, args.method = int(z["layer"]), str(z["method"])
    return z["V"], z["U"], z["grand"], float(z["r"])


def projection(act, V, U, grand, r):
    """相對於故事總平均的投影，單位是 r（和 alpha 同單位）。"""
    d = act - grand
    d = d - (d @ U.T) @ U
    return d @ V.T / r


# ---------------------------------------------------------------- steer

def rep4(text):
    t = re.sub(r"\s", "", text)
    g = [t[i:i + 4] for i in range(len(t) - 3)]
    return 1 - len(set(g)) / len(g) if g else 0.0


JUDGE_OPTIONS = EMOTIONS + [NEUTRAL]


def judge(model, tok, text):
    """讓未加向量的模型判斷文字情緒，回傳 7 個選項的機率。不使用情緒向量，作為獨立的第二種分數。"""
    letters = "ABCDEFG"
    opts = "\n".join(f"{l}. {o}" for l, o in zip(letters, JUDGE_OPTIONS))
    q = f"以下這段文字表現出的主要情緒是哪一個？\n\n「{text}」\n\n{opts}\n\n只回答一個英文字母。"
    lg = model(mx.array([chat_ids(tok, q)]))[0, -1].astype(mx.float32)
    ids = mx.array([tok.encode(l, add_special_tokens=False)[0] for l in letters])
    return np.array(mx.softmax(lg[ids]))


def cmd_steer(args):
    V, U, grand, r = load_vectors(args)
    ex = load_json(args.out / "extract.json", {})
    if not ex.get("passed") and not args.force:
        raise SystemExit("extract 的正確率沒有明顯高於亂猜，不應該往下做（要硬跑請加 --force）")
    model, tok, layer = load_model(args)

    rng = np.random.default_rng(12345)
    R = rng.standard_normal((N_RANDOM, V.shape[1]))
    R = R - (R @ U.T) @ U  # 和情緒向量做一樣的處理，長度也一樣
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    names = EMOTIONS + [f"隨機{i+1}" for i in range(N_RANDOM)]
    D = np.concatenate([V, R])
    conds = [("基準", 0.0, np.zeros(V.shape[1]))] + [
        (n, a, a * r * d) for n, d in zip(names, D) for a in ALPHAS]

    path = args.out / "steer.json"
    saved = load_json(path, {})
    key = {"model": args.model, "layer": layer, "r": r, "max_tokens": args.max_tokens,
           "method": args.method, "vec": round(float(np.abs(V).sum()), 4)}
    rows = saved.get("rows", []) if saved.get("key") == key else []
    have = {(x["prompt"], x["vector"], x["alpha"]) for x in rows}

    # 先用保留主題的故事檢查「模型判斷」這種分數本身準不準
    args.per_topic = ex["per_topic"]
    chk = [s for s in load_texts(args, args.method) if s["topic"] in held_topics()]
    judge_hit = sum(JUDGE_OPTIONS[int(judge(model, tok, s["text"]).argmax())] == s["emotion"] for s in chk)
    print(f"模型判斷在保留主題上的正確率：{judge_hit}/{len(chk)}（7 選 1）")

    with LayerHook(model, layer) as hook:
        for pi, prompt in enumerate(STEER_PROMPTS):
            ids = chat_ids(tok, prompt)
            todo = [c for c in conds if (pi, c[0], c[1]) not in have]
            for i in range(0, len(todo), args.batch):
                part = todo[i:i + args.batch]
                deltas = np.stack([c[2] for c in part]).astype(np.float32)
                outs, done = greedy_batch(model, tok, hook, ids, deltas, args.max_tokens)
                for (name, a, _), toks, fin in zip(part, outs, done):
                    text = tok.decode(toks).strip()
                    if text:
                        proj = projection(read_vec(model, tok, hook, text, args.method), V, U, grand, r)
                        jp = judge(model, tok, text)
                    else:
                        proj, jp = np.full(6, np.nan), np.full(7, np.nan)
                    rows.append({"prompt": pi, "vector": name, "alpha": a, "text": text,
                                 "finished": fin, "rep4": rep4(text),
                                 "proj": [float(x) for x in proj], "judge": [float(x) for x in jp]})
                save_json(path, {"key": key, "judge_check": [judge_hit, len(chk)], "rows": rows})
                print(f"提示 {pi+1}/{len(STEER_PROMPTS)}：{min(i+args.batch, len(todo))}/{len(todo)}", flush=True)
    write_results(args, rows, ex, (judge_hit, len(chk)))


def beats_random(a, d, rnd):
    """alpha 為正時要大於 0 且大於所有隨機向量；為負時方向相反。"""
    s = 1 if a > 0 else -1
    return s * d > 0 and all(s * d > s * x for x in rnd)


def write_results(args, rows, ex, jc):
    order = ["基準"] + EMOTIONS + [f"隨機{i+1}" for i in range(N_RANDOM)]
    rows = sorted(rows, key=lambda x: (x["prompt"], order.index(x["vector"]), x["alpha"]))
    base = {x["prompt"]: x for x in rows if x["vector"] == "基準"}
    rand = [n for n in order if n.startswith("隨機")]

    def delta(vec, a, e, field):
        i = EMOTIONS.index(e)
        d = [x[field][i] - base[x["prompt"]][field][i] for x in rows if x["vector"] == vec and x["alpha"] == a]
        return float(np.nanmean(d))

    def rep(vec, a):
        g = [x["rep4"] for x in rows if x["vector"] == vec and x["alpha"] == a]
        return float(np.mean(g)), sum(x > LOOP_THRESHOLD for x in g), len(g)

    L = [f"# 加向量結果：{args.model}", "",
         f"抽法 {ex['method']}（{METHOD_NAMES[ex['method']]}），第 {ex['layer']} 層，r = {ex['r']:.2f}，greedy decoding，{len(STEER_PROMPTS)} 個提示，每段最多 {args.max_tokens} token。",
         "向量加在 prompt 和生成的所有 token 上。每格都是相對於 alpha = 0 基準的平均變化。", "",
         "- 投影分數：把生成文字交給未加向量的模型重讀，算它在該情緒方向上的投影（單位 r）。",
         f"- 模型判斷：未加向量的模型 7 選 1 判斷情緒的機率。這個分數在保留主題故事上答對 {jc[0]}/{jc[1]}。",
         f"- 重複率：4 字片段重複率，超過 {LOOP_THRESHOLD} 算跳針。", "",
         "## 情緒向量與隨機向量比較", "",
         "| 情緒 | alpha | 投影：情緒向量 | 投影：隨機最強（平均） | 判斷：情緒向量 | 判斷：隨機最強（平均） | 重複率 | 跳針 | 兩種都贏 |",
         "|---|---|---|---|---|---|---|---|---|"]
    verdict = {}
    for e in EMOTIONS:
        for a in ALPHAS:
            m, bad, n = rep(e, a)
            rnd = {f: [delta(q, a, e, f) for q in rand] for f in ("proj", "judge")}
            best = max if a > 0 else min  # 和 alpha 同方向變化最大的隨機向量
            rp = f"{best(rnd['proj']):+.3f}（{np.mean(rnd['proj']):+.3f}）"
            rj = f"{best(rnd['judge']):+.2f}（{np.mean(rnd['judge']):+.2f}）"
            wins = [beats_random(a, delta(e, a, e, f), rnd[f]) for f in ("proj", "judge")]
            verdict[e, a] = all(wins), bad <= MAX_LOOPS
            mark = "是" if all(wins) else "只有投影" if wins[0] else "只有判斷" if wins[1] else "否"
            L.append(f"| {e} | {a:+.1f} | {delta(e, a, e, 'proj'):+.3f} | {rp} | "
                     f"{delta(e, a, e, 'judge'):+.2f} | {rj} | {m:.2f} | {bad}/{n} | {mark} |")
    L += ["", "## 判定", "",
          f"有效：至少一個正的 alpha，投影和模型判斷都勝過全部 {N_RANDOM} 個隨機向量。"
          f"可用：兩種都贏，而且最多 {MAX_LOOPS} 個提示跳針。每種情緒有多個 alpha 可以過關，仍可能有巧合。", "",
          "| 情緒 | 有效 | 可用的正 alpha | 負 alpha 反向有效 |", "|---|---|---|---|"]
    for e in EMOTIONS:
        pos = [a for a in ALPHAS if a > 0]
        ok = [f"{a:+.1f}" for a in pos if all(verdict[e, a])]
        neg = [f"{a:+.1f}" for a in ALPHAS if a < 0 and verdict[e, a][0]]
        L.append(f"| {e} | {'有效' if any(verdict[e, a][0] for a in pos) else '沒有效果'} | "
                 f"{'、'.join(ok) or '無'} | {'、'.join(neg) or '無'} |")
    L += ["", "## 重複率：基準與隨機向量（隨機向量合併計算）", "", "| 向量 | alpha | 重複率 | 跳針 |", "|---|---|---|---|"]
    m, bad, n = rep("基準", 0.0)
    L.append(f"| 基準 | +0.0 | {m:.2f} | {bad}/{n} |")
    for a in ALPHAS:
        rs = [rep(q, a) for q in rand]
        L.append(f"| 隨機 {N_RANDOM} 個 | {a:+.1f} | {np.mean([x[0] for x in rs]):.2f} | "
                 f"{sum(x[1] for x in rs)}/{sum(x[2] for x in rs)} |")
    L += ["", "## 全部生成文字", ""]
    for pi, prompt in enumerate(STEER_PROMPTS):
        L += [f"### 提示 {pi+1}：{prompt}", ""]
        for x in (x for x in rows if x["prompt"] == pi):
            flags = ("　**跳針**" if x["rep4"] > LOOP_THRESHOLD else "") + ("" if x["finished"] else "　（到長度上限截斷）")
            j = JUDGE_OPTIONS[int(np.argmax(x["judge"]))] if x["text"] else "無輸出"
            pr = "、".join(f"{e} {s:+.2f}" for e, s in zip(EMOTIONS, x["proj"]))
            L += [f"**{x['vector']}　alpha = {x['alpha']:+.1f}**{flags}", "",
                  f"重複率 {x['rep4']:.2f}；模型判斷：{j}；投影：{pr}", "",
                  "> " + (x["text"].replace("\n", "\n> ") or "（空白）"), ""]
    (args.out / "results.md").write_text("\n".join(L), "utf-8")
    print("\n".join(L[:L.index("## 全部生成文字")]))
    print(f"已寫入 {args.out / 'results.md'}")


# ---------------------------------------------------------------- probe

def cmd_probe(args):
    V, U, grand, r = load_vectors(args)
    model, tok, layer = load_model(args)
    with LayerHook(model, layer) as hook:
        acts = layer_acts(model, tok, hook, args.text)
    if skip_for(len(acts)) == 0:
        print(f"注意：只有 {len(acts)} 個 token，沒有略過開頭，分數較不可靠")
    s = projection(read_vec(model, tok, hook, args.text, args.method), V, U, grand, r)
    for i in np.argsort(-s):
        print(f"{EMOTIONS[i]}  {s[i]:+.3f}")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default=DEFAULT_MODEL)
    common.add_argument("--out", type=Path, default=Path("out"), help="不同模型請用不同資料夾，例如 out9b")
    common.add_argument("--layer", type=int, default=0, help="從 1 數，預設為總層數的一半")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", parents=[common]).set_defaults(f=cmd_check)
    p = sub.add_parser("stories", parents=[common])
    p.add_argument("--per-topic", type=int, default=1)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--style", choices=["third", "first", "neutral"], default="third",
                   help="third：第三人稱故事加中性文字；first：第一人稱獨白；neutral：只寫中性文字")
    p.add_argument("--max-tries", type=int, default=15)
    p.set_defaults(f=cmd_stories)
    p = sub.add_parser("compare", parents=[common])
    p.add_argument("--per-topic", type=int, default=1)
    p.set_defaults(f=cmd_compare)
    p = sub.add_parser("extract", parents=[common])
    p.add_argument("--method", choices=list(METHODS), help="預設用 compare 選中的")
    p.add_argument("--per-topic", type=int, default=1)
    p.set_defaults(f=cmd_extract)
    p = sub.add_parser("steer", parents=[common])
    p.add_argument("--batch", type=int, default=13)  # 每個提示 65 種條件，剛好 5 批
    p.add_argument("--max-tokens", type=int, default=160)
    p.add_argument("--force", action="store_true")
    p.set_defaults(f=cmd_steer)
    p = sub.add_parser("probe", parents=[common])
    p.add_argument("--text", required=True)
    p.set_defaults(f=cmd_probe)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.f(args)


if __name__ == "__main__":
    main()
