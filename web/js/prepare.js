// 생성 전 미리 준비: 화면의 지금 설정으로 만들 다음 장에 필요한 것 — WebNN 세션(크기 · 참조 · 구도 제어), 참조 이미지의 K/V, 구도 그림의 조건 벡터, 인페인트할 그림의 인코딩 — 을
// 생성을 누르기 전에 만들어 둔다. 하는 일은 생성이 하는 것과 같은 함수들이다(generate.js가 같은 것을 다시 불러도 이미 있으면 바로 지나간다).
// 언제 부를지는 화면(preload.js)이 정한다. 생성 · 모델 로드와 겹치지 않게 GPU 차례(runGpuWork)를 받아 돈다.
import { $t } from "./i18n.js";
import { hasSnaprefInputs } from "./dit-feed.js";
import { log } from "./host.js";
import { encodeEdit } from "./inpaint.js";
import { llliteForJob } from "./lllite.js";
import { syncLoraStrength } from "./loader.js";
import { runGpuWork } from "./lllite-state.js";
import { Superseded, checkPrep, isWanted, prepKey, setRunning, wantPrep } from "./prep-gate.js";
import { queueBusy } from "./queue-state.js";
import { ditNeedsReload } from "./reload.js";
import { ditSessions, loadState, sess } from "./sessions.js";
import { snaprefForJob, webnnSessionForJob } from "./snapref.js";
import { opfsUnavailable } from "./weights.js";

// 캐시를 비운 뒤에는 세션을 다시 만들려면 수 GB를 내려받아야 한다 — 그런 일은 생성을 누를 때만 한다. 모델을 다시 올리면(ditGen) 풀린다
let clearedGen = null;
const cacheCleared = () => void (clearedGen = loadState.ditGen);

// job = queue.js의 작업 가운데 prepKey가 보는 항목들. 도중에 구성이 바뀌면(stopPrepare · 다른 장의 생성 · 모델 로드) 조용히 그만둔다
async function prepare(job) {
  const key = prepKey(job);
  wantPrep(key);
  await loadState.warmup;
  await runGpuWork(async () => {
    const dit = sess.dit;
    // 차례를 기다리는 동안 바뀌었거나, 생성이 이미 시작했다(생성이 스스로 준비한다)
    if (!isWanted(key) || queueBusy() || loadState.loading || !dit || dit !== ditSessions[job.modelKey] || ditNeedsReload(dit)) return;
    if (job.speed || (dit.staticLat && !dit.wnnDyn) || opfsUnavailable() || clearedGen === loadState.ditGen) return;
    const t0 = performance.now(),
      H = job.pxH / 8,
      W = job.pxW / 8;
    setRunning(key);
    try {
      await syncLoraStrength();
      await encodeEdit(job);
      if (dit.staticLat) await webnnSessionForJob(job);
      if (job.snapref && (sess.dit.staticLat || hasSnaprefInputs(sess.dit))) (await snaprefForJob(job, H, W)).dispose();
      await checkPrep();
      const control = job.lllite?.filter((s) => !s.source.draft); // 인페인트의 조건은 칠한 곳이 정해져야 만든다(생성을 누를 때, 약 0.3초)
      if (control?.length) (await llliteForJob({ ...job, lllite: control }, H, W, job.steps)).dispose();
      const sec = (performance.now() - t0) / 1000;
      if (sec > 0.5) log($t("prepare.done", { sec: sec.toFixed(1) }), "ok");
    } catch (e) {
      if (e instanceof Superseded) return;
      console.error(e);
      log($t("prepare.failed", { error: e.message }), "dim"); // 생성할 때 다시 해 본다
    } finally {
      setRunning(null);
    }
  });
}
const stopPrepare = () => wantPrep(null);

export { cacheCleared, prepare, stopPrepare };
