// LoRA 파일들의 텐서를 DiT의 층에 짝짓는다 — 슬롯에 넣는 쪽(workers/lora-worker.js)과 가중치에 합치는 쪽(lora-bake.js)이 같이 쓴다.
import { $t } from "./i18n.js";
import { classifyLoraKey } from "./safetensors.js";

const MAX_RANK = 128; // 슬롯 하나의 최대 랭크

// 파일 하나의 모듈들: { mods: 모듈 → { up, down, alpha }, skip: 건너뛴 키의 수 }
function loraModulesOf(tensors) {
  const mods = new Map(),
    skip = { te: 0, unknown: 0 };
  for (const [k, t] of tensors) {
    const c = classifyLoraKey(k);
    if (c.skip) {
      skip[c.skip === "te" ? "te" : "unknown"]++;
      continue;
    }
    if (!mods.has(c.mod)) mods.set(c.mod, {});
    mods.get(c.mod)[c.role] = t;
  }
  return { mods, skip };
}
const loraRank = (tensors) => Math.max(0, ...[...loraModulesOf(tensors).mods.values()].map((m) => m.down?.shape[0] ?? 0));

// items = [{ src: parseSafetensors의 결과, weight }], entries = lora_manifest의 층 목록
// → { plan: [{ e, parts: [{ src, ent, r, weight }] }](LoRA가 있는 층만), notes(알릴 것들) }
function planLora(items, entries) {
  const perLora = items.map((it) => ({ it, ...loraModulesOf(it.src.tensors), seen: new Set() }));
  const plan = [];
  let missing = 0,
    mismatch = 0;
  for (const e of entries) {
    const km = e.key.match(/^b(\d+)_(.+)$/),
      mod = `blocks_${km[1]}_${km[2]}`,
      parts = [];
    for (const { it, mods, seen } of perLora) {
      const ent = mods.get(mod);
      if (!ent || !ent.down || !ent.up) continue;
      const [r, K] = ent.down.shape,
        N = ent.up.shape[0];
      if (K !== e.K || N !== e.N || ent.up.shape[1] !== r) {
        mismatch++;
        continue;
      }
      seen.add(mod);
      if (it.weight) parts.push({ src: it.src, ent, r, weight: it.weight });
    }
    if (parts.length) plan.push({ e, parts });
    else missing++;
  }
  const sum = (f) => perLora.reduce((s, pl) => s + f(pl), 0);
  const extra = sum((pl) => [...pl.mods.keys()].filter((m) => !pl.seen.has(m)).length),
    skipTe = sum((pl) => pl.skip.te),
    skipUnknown = sum((pl) => pl.skip.unknown);
  // cut: 랭크를 줄였다는 말(슬롯에 넣을 때만)
  const notes = (cut = "") =>
    [
      missing && $t("loraWorker.emptySlots", { missing }),
      extra && $t("loraWorker.outsideModules", { extra }),
      skipTe && $t("loraWorker.teKeysIgnored", { skipTe }),
      skipUnknown && $t("loraWorker.unsupportedKeys", { skipUnknown }),
      cut,
      mismatch && $t("loraWorker.dimMismatch", { mismatch }),
    ]
      .filter(Boolean)
      .join(" · ");
  return { plan, notes };
}

export { MAX_RANK, loraRank, planLora };
