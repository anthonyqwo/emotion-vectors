# emotion-vectors

從 Qwen3.5 的中間層抽出「害怕、生氣、平靜、開心、難過、委屈」六個情緒方向，再加回模型，觀察生成的文字怎麼變。全部在一台 Mac mini（M4、16GB 記憶體）上用 [MLX](https://github.com/ml-explore/mlx) 完成。

## 結果

情緒向量要在**兩種分數上都勝過 10 個同樣長度的隨機向量**才算有效。這個標準在跑實驗之前就訂好了。4B 和 9B 都是 4-bit 量化版，向量各自抽取，不混用。

| 情緒 | 4B 可用 alpha | 9B 可用 alpha | 實際看文字 |
|---|---|---|---|
| 開心 | 0.1～0.3 | 0.1～0.3 | 兩個模型都最明顯 |
| 害怕 | 0.2～0.3 | 0.2～0.3 | 兩個模型都明顯 |
| 平靜 | 0.2～0.3 | 0.1～0.3 | 證據較弱，因為不加向量時多半就是平靜 |
| 難過 | 沒有效果 | 0.2～0.3 | 9B 在回家路上和雨天兩個提示明顯變難過 |
| 生氣 | 沒有效果 | 0.2～0.3 | 9B 只有信箱提示明顯生氣 |
| 委屈 | 0.3，效果極小 | 0.3 | 9B 只有回家路上被判為委屈，而且直接寫出「委屈」兩個字 |

9B 六種情緒都過關，4B 是四種。「生氣」和「委屈」要保守看待：隨機向量幾乎不會產生這兩種情緒，所以很小的變化就能過關。

**同一個提示加上不同向量的開頭**（4B，提示：「請用第一人稱寫一段話，描述你今天下班回家的路上。」，alpha = 0.3）：

> **不加向量**：剛結束一天的工作，我背著沉重的公文包，踏出大樓時，城市的喧囂似乎才剛剛退去。……
>
> **害怕**：剛結束了一整天的會議，我的雙腿像灌了鉛般沉重，每一步都拖曳著疲憊的餘韻。……我下意識地拉低領口，試圖掩飾顫抖的呼吸，卻仍被無數雙目光穿透……
>
> **開心**：今天下班回家的路上，陽光透過樹梢灑下斑駁的光暈，將柏油路面染成了金黃色。我輕輕哼著一首剛聽到的流行歌曲，步伐變得輕快……

這兩個是效果最明顯的例子。所有生成文字，包括沒有效果的，都在 [out/results.md](out/results.md)（4B）和 [out9b/results.md](out9b/results.md)（9B）。

**「委屈」比較像「難過」還是「生氣」？** 分不出來。兩個模型的方向相反，而且 95% 區間都大幅重疊：

| | 委屈和難過 | 委屈和生氣 |
|---|---|---|
| 4B | -0.03（-0.27～0.21） | +0.12（-0.12～0.24） |
| 9B | +0.18（-0.07～0.25） | +0.10（-0.07～0.17） |

數字是 cosine 相似度。六個向量都減掉了共同平均，所以彼此無關時大約是 -0.2，不是 0。

## 做法

1. 讓模型為每種情緒寫短文，15 個日常主題，文中不直接出現情緒詞。另外寫中性說明文字。
2. 讓模型重讀這些短文，取第 16 層（共 32 層）的輸出，略過前 20 個 token 後平均。
3. 每種情緒的平均減掉總平均，投影掉中性文字的主成分，正規化成單位向量 v。
4. 生成時在同一層加上 `alpha × r × v`，r 是該層激活值的平均長度。

用 4B 比較過三種抽法，只用 12 個訓練主題做交叉驗證來挑選：

| 抽法 | 正確率（亂猜 17%） |
|---|---|
| 第三人稱故事，整篇平均 | 63/72 |
| **第一人稱獨白，整篇平均** | **66/72** |
| 第一人稱獨白，接「我現在的心情是」取最後一個 token | 40/72 |

選中的抽法在另外 3 個從未參與挑選的主題上答對 17/18。9B 直接沿用，同樣是 17/18。前兩種只差 3 篇，不足以說第一人稱一定比較好。

## 限制

- 只有 5 個提示，每段最多 160 token，多數沒寫完就被截斷。
- 訓練短文和情緒判斷都來自被測試的模型自己，不代表抓到了人類寫作中的情緒。
- 每種情緒有 3 個正的 alpha 可以過關，仍可能有巧合。
- 所有輸出都沒有跳針，所以還不知道 alpha 的上限。
- 「委屈」採用的定義是「被誤會或受到不公平對待，卻說不出口」，換一種定義，結果可能不同。

## 自己跑一次

需要 Apple Silicon 的 Mac 和 Python 3。4B 模型約 3GB，第一次執行時會自動下載。

```bash
python3 -m venv .venv && .venv/bin/pip install mlx-lm numpy

.venv/bin/python emotion_steer.py check                  # 確認 hook 正確
.venv/bin/python emotion_steer.py stories --batch 16     # 第三人稱故事與中性文字
.venv/bin/python emotion_steer.py stories --style first --batch 16
.venv/bin/python emotion_steer.py compare                # 比較三種抽法
.venv/bin/python emotion_steer.py extract                # 抽取並驗證
.venv/bin/python emotion_steer.py steer                  # 加回去生成
.venv/bin/python emotion_steer.py probe --text "一段文字"
```

9B（約 5.6GB）不重新挑選抽法：

```bash
M="--model mlx-community/Qwen3.5-9B-MLX-4bit --out out9b"
.venv/bin/python emotion_steer.py stories ${=M} --style neutral   # ${=M} 是 zsh 語法，bash 請用 $M
.venv/bin/python emotion_steer.py stories ${=M} --style first
.venv/bin/python emotion_steer.py extract ${=M} --method B
.venv/bin/python emotion_steer.py steer ${=M}
```

`out/` 和 `out9b/` 裡已經有這次的結果，`stories` 和 `steer` 會跳過已完成的部分。想從頭重跑，請加 `--out 新資料夾`。

完整的實驗計劃、判定標準和決策紀錄在 [CLAUDE.md](CLAUDE.md)。

## 授權

[MIT](LICENSE)
