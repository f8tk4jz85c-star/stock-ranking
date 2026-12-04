"""株価を取得して data.json を作る。GitHub Actions から毎営業日に実行される。"""
import csv, json, os, re, datetime as dt
import numpy as np
import yfinance as yf

with open("tickers.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

symbols = [r["code"] + ".T" for r in rows]
raw = yf.download(symbols, period="5y", auto_adjust=True,
                  group_by="ticker", threads=True, progress=False)

def monthly(close):
    g = close.groupby([close.index.year, close.index.month]).last()
    return [[f"{y}-{m:02d}", round(float(v), 1)] for (y, m), v in g.iloc[-61:].items()]


items = []
for r in rows:
    sym = r["code"] + ".T"
    try:
        close = raw[sym]["Close"].dropna()
    except KeyError:
        continue
    if len(close) < 6:
        continue
    last, prev, d5 = float(close.iloc[-1]), float(close.iloc[-2]), float(close.iloc[-6])
    # --- 1年先の目安用: 過去の値動きから年率の上がり方(mu)とブレ(sigma)を計算 ---
    mu = sigma = None
    if len(close) >= 250:
        lr = np.log(close.astype(float)).diff().dropna()
        sigma = float(lr.std() * np.sqrt(252))
        # 過去の上がり方は偶然を多く含むため半分に割り引き、上下限も設ける
        mu = float(np.clip(lr.mean() * 252 * 0.5, -0.10, 0.15))
    hi1y = float(close.iloc[-250:].max())
    r1y = (last / float(close.iloc[-250]) - 1) * 100 if len(close) >= 250 else None
    items.append({
        "code": r["code"],
        "name": r["name"],
        "price": round(last, 1),
        "chg1d": round((last / prev - 1) * 100, 2),
        "chg5d": round((last / d5 - 1) * 100, 2),
        "spark": [round(float(v), 1) for v in close.iloc[-30:]],
        "m": monthly(close),  # 過去5年の月末終値（最新月は直近の終値）
        "mu": None if mu is None else round(mu, 4),
        "sigma": None if sigma is None else round(sigma, 4),
        "fromHigh": round((last / hi1y - 1) * 100, 1),   # 1年高値からの下落率
        "r1y": None if r1y is None else round(r1y, 1),   # 1年騰落率
    })

# ---------- AIの見立て（任意）----------
# 環境変数 ANTHROPIC_API_KEY があるときだけ動く。無ければ何もせず、ページにも出ない。
def ai_views(targets):
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not key:
        print("ANTHROPIC_API_KEY なし: AIの見立てはスキップ")
        return
    import anthropic
    client = anthropic.Anthropic(api_key=key)
    for it in targets:
        facts = (f"銘柄: {it['name']}（東証{it['code']}）/ 株価 {it['price']}円 / 前日比 {it['chg1d']}% / "
                 f"5営業日 {it['chg5d']}% / 1年騰落 {it['r1y']}% / 1年高値からの下落率 {it['fromHigh']}% / "
                 f"年率ブレ {None if it['sigma'] is None else round(it['sigma']*100)}%")
        prompt = (
            "あなたは個人投資家向けの解説者です。次の銘柄について、この先1か月ほどの『見立て』を書いてください。\n"
            + facts + "\n"
            "必要なら検索で最近のニュースを確認してよい。ただし、ニュースは検索で見つけた事実だけを使い、渡した数字以外の数値は作らないこと。\n"
            "当たる保証はない前提で、断定的な表現は避ける。\n"
            "出力はJSONのみ（前置き・コードブロック不要）:\n"
            '{"outlook":"強気|中立|弱気のどれか","reason":"根拠を日本語で2文以内","risk":"最大のリスクを日本語で1文"}'
        )
        try:
            resp = client.messages.create(
                model="claude-haiku-5-5", max_tokens=800,
                tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 2}],
                messages=[{"role": "user", "content": prompt}])
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            v = json.loads(re.search(r"\{.*\}", text, re.S).group())
            if v.get("outlook") in ("強気", "中立", "弱気"):
                it["ai"] = {"outlook": v["outlook"], "reason": str(v.get("reason", ""))[:300],
                            "risk": str(v.get("risk", ""))[:200]}
        except Exception as e:
            print("AI失敗:", it["code"], e)

picked = {}
for k in ("chg1d", "chg5d"):
    for it in sorted(items, key=lambda x: -x[k])[:5]:
        picked[it["code"]] = it
ai_views(list(picked.values()))

latest = max((raw[s]["Close"].dropna().index[-1] for s in symbols
              if s in raw.columns.get_level_values(0)), default=None)
out = {
    "asOf": latest.strftime("%Y-%m-%d") if latest is not None else None,
    "generatedAt": dt.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
    "items": items,
}
with open("data.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False)
print(f"{len(items)} 銘柄を保存 (基準日 {out['asOf']})")
