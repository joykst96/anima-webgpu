// '사용자 설정' 패널의 '체크포인트 변환해 넣기': 고른 모델 폴더 안에 .safetensors를 바로 변환해 넣는다.
// 변환 페이지(convert/)와 같은 Worker · 같은 선택지 · 같은 결과 폴더('<이름>_base' · '_turbo')다 — 실행은 convert-run.js가 맡고, 이 파일은 대화상자만 맡는다.
// 폴더는 읽기 권한으로 열려 있으므로(custom-ui.js) 변환을 누를 때 쓰기 권한을 청한다(브라우저가 한 번 묻는다).
// 템플릿 그래프는 변환 페이지와 같은 곳(이 페이지 기준 out/dit/)에서 받는다.
// Turbo LoRA는 기본이 '공식 LoRA 받아 쓰기'(Hugging Face → 브라우저 저장소, convert-run.js officialTurboLora), 직접 고른 파일도 된다.
import { $, log } from "./dom.js";
import { settings } from "./settings.js";
import { convertFolderName, OFFICIAL_LORA, snaprefConvertible, startConvert, TURBO_LORA } from "./convert-run.js";

const TEMPLATE_DIR = new URL("out/dit/", document.baseURI).href;

// getDir(): 지금 열려 있는 폴더(FileSystemDirectoryHandle) 또는 null
// onDone(folders): 변환이 끝난 뒤 — folders = { base, turbo? } (폴더 안에 생긴 하위 폴더 이름). 목록을 다시 훑는 일은 custom-ui.js가 한다.
export function initCustomConvert({ getDir, onDone }) {
  const dlg = $("cvDialog"),
    stat = $("cvStat"),
    bar = $("cvBar");
  let job = null, // 변환 중이면 startConvert가 돌려준 것
    first = true;

  const inputs = ["cvCkpt", "cvTurbo", "cvLoraOfficial", "cvLoraFile", "cvLora", "cvWebnn", "cvWebnn8", "cvSnapref", "cvName"].map($);
  $("cvLoraOfficialText").textContent = `공식 ${TURBO_LORA.label} 받아 쓰기 (${(TURBO_LORA.size / 2 ** 20).toFixed(0)}MB)`;
  let snaprefOk = true;

  function update() {
    const busy = !!job,
      dir = getDir(),
      ckpt = $("cvCkpt").files[0],
      turbo = $("cvTurbo").checked,
      pickFile = $("cvLoraFile").checked;
    for (const el of inputs) el.disabled = busy;
    $("cvLoraMode").hidden = !turbo;
    $("cvLora").disabled = busy || !turbo || !pickFile;
    $("cvSnapref").disabled = busy || !snaprefOk;
    $("btnCvStart").disabled = busy || !dir || !ckpt || (turbo && pickFile && !$("cvLora").files.length);
    $("btnCvCancel").hidden = !busy;
    $("btnCvClose").disabled = busy;
    if (!dir) return;
    const name = ckpt || $("cvName").value.trim() ? convertFolderName($("cvName").value, ckpt?.name ?? "") : "<체크포인트 이름>";
    $("cvDest").textContent = `저장 위치: ${dir.name}/${name}_base${turbo ? ` · ${dir.name}/${name}_turbo` : ""}`;
  }

  async function open() {
    if (!getDir()) return;
    if (first) {
      first = false;
      // 지금 WebNN으로 쓰고 있으면 그 가중치 종류를 미리 체크해 둔다(안 만들면 이 모델은 표준 커널로 로드된다)
      if (settings.precision === "webnn") $(settings.webnnWeights === "int8" ? "cvWebnn8" : "cvWebnn").checked = true;
      snaprefConvertible(TEMPLATE_DIR).then((ok) => {
        if (ok) return;
        snaprefOk = false;
        $("cvSnapref").checked = false;
        $("cvSnaprefText").textContent = "참조 이미지(SnapRef)용 그래프 — 이 배포에는 템플릿이 없어 만들 수 없습니다";
        update();
      });
    }
    if (!job) {
      stat.textContent = "";
      bar.style.width = "0";
    }
    update();
    dlg.showModal();
  }

  async function start() {
    const dir = getDir(),
      ckpt = $("cvCkpt").files[0],
      lora = !$("cvTurbo").checked ? null : $("cvLoraFile").checked ? $("cvLora").files[0] : OFFICIAL_LORA;
    if (!dir || !ckpt || job) return;
    // 쓰기 권한: 클릭 안에서 청해야 한다. 이미 있으면 묻지 않고 지나간다.
    try {
      if (dir.requestPermission && (await dir.requestPermission({ mode: "readwrite" })) !== "granted") {
        stat.textContent = "폴더에 쓸 권한을 받지 못해 변환하지 않았습니다.";
        return;
      }
    } catch (e) {
      stat.textContent = `폴더 쓰기 권한 확인 실패: ${e.message}`;
      return;
    }
    job = startConvert({
      dir,
      folder: convertFolderName($("cvName").value, ckpt.name),
      ckpt,
      lora,
      webnn: $("cvWebnn").checked,
      webnn8: $("cvWebnn8").checked,
      snapref: $("cvSnapref").checked,
      templateDir: TEMPLATE_DIR,
      onProgress: ({ frac, stage, seconds }) => {
        bar.style.width = frac * 100 + "%";
        stat.textContent = `${stage} ${(frac * 100) | 0}% (${seconds.toFixed(0)}s)`;
      },
    });
    stat.textContent = "변환 준비 중...";
    update();
    try {
      const { meta, folders, skipped = [] } = await job.done;
      job = null;
      const made = Object.values(folders).map((f) => `${dir.name}/${f}`).join(", ");
      // 템플릿이 서버에 없어 빠진 그래프(없어도 되는 것): 그 기능만 빠지고 나머지는 동작한다
      log(`체크포인트 변환 완료 ${meta.seconds}s — ${made}` + (skipped.length ? ` (참조 이미지용 그래프 ${skipped.length}개는 서버에 템플릿이 없어 건너뜀)` : ""), "ok");
      dlg.close();
      await onDone(folders);
    } catch (e) {
      job = null;
      if (e.name !== "AbortError") stat.textContent = `실패: ${e.message}`;
    } finally {
      update();
    }
  }

  async function cancel() {
    const j = job;
    if (!j) return;
    $("btnCvCancel").disabled = true;
    stat.textContent = "취소하는 중...";
    const removed = await j.cancel();
    $("btnCvCancel").disabled = false;
    bar.style.width = "0";
    stat.textContent = removed ? "변환을 취소했습니다. 만들던 폴더는 지웠습니다." : "변환을 취소했습니다.";
    update();
  }

  $("btnCustomConvert").onclick = open;
  $("btnCvStart").onclick = start;
  $("btnCvCancel").onclick = cancel;
  for (const id of ["cvCkpt", "cvLora", "cvTurbo", "cvLoraOfficial", "cvLoraFile"]) $(id).addEventListener("change", update);
  $("cvName").addEventListener("input", update);
  // 변환 중에는 Esc · ×로 닫히지 않는다(실수로 몇 분짜리 변환을 끊지 않게) — 끊으려면 [취소]
  dlg.addEventListener("cancel", (e) => job && e.preventDefault());
  // 변환 중에 페이지를 떠나면 쓰다 만 폴더가 남는다 → 브라우저가 한 번 묻게 한다
  window.addEventListener("beforeunload", (e) => job && e.preventDefault());
}
