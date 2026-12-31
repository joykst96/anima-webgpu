// ── 셰이더 워밍업 ──
// 세션을 새로 만든 직후의 첫 생성은 셰이더 파이프라인 준비로 느리다(1024² 17.1s vs 이후 12.4s).
// 이 비용은 해상도와 무관하게 세션당 한 번이라(워밍업 안 한 832×1216도 패널티 없음 확인),
// 작은 해상도(256²)로 TE → 어댑터 → DiT 1회 → VAE 1회를 미리 돌려 둔다 (첫 생성 17.1 → 13.3s, 워밍업 5.7s).
// 로드 완료 후 백그라운드로 돌고, 생성·재로드는 끝날 때까지 기다린다. 입력 값은 결과와 무관(커널 준비용).
import { $t } from "./i18n.js";
import { CTX_DIM, CTX_LEN, LAT_C } from "./constants.js";
import { contextFeed, idleLllite, idleSnaprefFeed, loraFeed } from "./dit-feed.js";
import { emit, log } from "./host.js";
import { PIXEL_FEAT } from "./onnx-tap.js";
import { disposeRun, makeF16Tensor, tensorPool } from "./ort.js";
import { sess } from "./sessions.js";
import { decodeLatent } from "./vae.js";

const WARMUP = { h: 32, w: 32 }; // latent 32×32 = 256px
async function warmup(label) {
  const t0 = performance.now();
  const preparing = $t("loader.readyPreparingShaders", { label });
  emit("anima:load-status", { text: preparing });
  const { t, keep, dispose } = tensorPool(),
    outs = [];
  const zeroLat = ({ h, w }) => keep(makeF16Tensor(new Float32Array(LAT_C * h * w), [1, LAT_C, 1, h, w]));
  const run = async (s, feed) => {
    const o = await s.run(feed);
    outs.push(o);
    return o;
  };
  try {
    const te = await run(sess.te, {
      input_ids: t("int64", BigInt64Array.of(1n, 2n, 3n), [1, 3]),
      attention_mask: t("int64", BigInt64Array.of(1n, 1n, 1n), [1, 3]),
    });
    await run(sess.adapter, { qwen_hidden_states: te[Object.keys(te)[0]], t5_input_ids: t("int64", BigInt64Array.of(1n), [1, 1]) });
    const lat = zeroLat(WARMUP);
    // 정적 그래프(WebNN)는 자기 해상도만 받는다 — DiT와 픽셀 헤드는 그 크기로 (VAE는 아래에서 종전대로 256²)
    const size = sess.dit.staticLat ?? WARMUP;
    const ditLat = sess.dit.staticLat ? zeroLat(size) : lat;
    const context = keep(makeF16Tensor(new Float32Array(CTX_LEN * CTX_DIM), [1, CTX_LEN, CTX_DIM]));
    const cross = contextFeed(sess.dit, context),
      lf = loraFeed(sess.dit, 1);
    // SnapRef 타깃용 그래프 · 구도 제어의 늘어난 입력은 0으로(참조 길이 0) 채운다
    const idle = [idleSnaprefFeed(sess.dit), idleLllite(sess.dit, size.h, size.w)];
    idle.forEach((i) => i.own.forEach(keep));
    const ditOut = await run(sess.dit, { latent: ditLat, timesteps: t("float32", Float32Array.of(1), [1]), ...cross.feed, ...lf.feed, ...idle[0].feed, ...idle[1].feed }).finally(() => {
      cross.dispose();
      lf.dispose();
    });
    if (sess.pixelHead && ditOut[PIXEL_FEAT]) {
      // 픽셀 헤드로 디코드할 구성: 헤드를 데우고 VAE는 돌리지 않는다 — VAE를 한 번이라도 돌리면 그 중간 버퍼가 GPU 캐시에 남는다(sessions.js releaseDit 주석)
      // latent는 DiT에 넣은 것과 같은 크기여야 한다(헤드가 특징의 크기에 맞춰 latent를 나눈다). WebNN은 256²가 아니라 세션의 크기라
      // lat을 넘기면 헤드의 Reshape가 실패해 워밍업이 매번 건너뛰어졌다(2026-12-02 고침)
      await run(sess.pixelHead, { feat: ditOut[PIXEL_FEAT], latent: ditLat });
    } else {
      if (sess.vaeWebnn) {
        const { h, w } = sess.vaeWebnn.lat;
        (await decodeLatent(new Float32Array(LAT_C * h * w), h, w)).release();
      }
      if (sess.vaeHead) {
        const ho = await run(sess.vaeHead, { latent: lat });
        const midName = sess.vaeTail.inputNames.find((n) => n !== "latent");
        await run(sess.vaeTail, { [midName]: ho[Object.keys(ho)[0]], latent: lat });
      } else await run(sess.vae, { latent: lat });
    }
    log($t("loader.warmupDone", { sec: ((performance.now() - t0) / 1000).toFixed(1) }), "dim");
  } catch (e) {
    // 워밍업 실패는 생성에 영향 없음 (첫 생성이 느릴 뿐)
    log($t("loader.warmupSkipped", { error: e.message }), "dim");
  }
  outs.forEach(disposeRun);
  dispose();
  emit("anima:load-status", { text: $t("loader.modelReady", { label }), replaces: preparing }); // 그사이 다른 문구로 바뀌었으면 그대로 둔다
}

export { warmup };
