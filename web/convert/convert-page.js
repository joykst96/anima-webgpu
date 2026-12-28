// 독립 변환 페이지: 로컬 safetensors → (사용자가 고른 폴더 | OPFS 임시 후 다운로드) — 생성 페이지 '사용자 설정'에서 그 파일들을 고른다.
// 다른 서브도메인에 따로 배포할 수 있다: 이 폴더(convert/) + js/convert-run.js + js/convert-core.js + js/safetensors.js + js/locale.js + js/i18n*.js + js/locales/ + js/theme.js +
// workers/convert-*.js + css/ +
// 템플릿 out/dit/animav10_*.onnx·*.lora_manifest.json(매핑표의 graphs·copies). 템플릿 경로는 이 페이지 기준 ../out/dit/ (?templates=로 바꿀 수 있음).
// 무엇을 어떤 순서로 쓰는지는 js/convert-core.js convertMap이 정한다(Node 도구 tools/convert-folder.mjs와 같은 함수) — 이 파일은 화면과 폴더 고르기만 맡는다.
// Worker를 띄우는 쪽(매핑표 주소 · 메시지 · 폴더 이름)은 js/convert-run.js — 생성 페이지 '사용자 설정'의 '체크포인트 변환해 넣기'와 같이 쓴다.
import { $t } from "../js/i18n.js";
import "../js/i18n-page.js"; // 문구를 다 바꾼 뒤에 돈다
import { urlSource } from "../js/convert-core.js";
import { convertFolderName, OFFICIAL_LORA, snaprefConvertible, startConvert, TURBO_LORA } from "../js/convert-run.js";

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const TEMPLATE_DIR = new URL(params.get("templates") || "../out/dit/", location.href).href;
// 폴더 저장(File System Access)이 없으면 OPFS에 쓰고 다운로드 링크를 준다. ?download=1이면 강제로 다운로드 방식.
const PICK = typeof window.showDirectoryPicker === "function" && !params.has("download");
const TMP = "anima-convert-out";

// 참조 이미지(SnapRef)용 그래프: 매핑표에 그 절이 있고 템플릿 폴더에 그래프가 있을 때만 만들 수 있다(SnapRef를 올리지 않은 배포에서는 끈다).
(async () => {
  const box = $("convSnapref");
  if (await snaprefConvertible(TEMPLATE_DIR)) return;
  box.checked = false;
  box.disabled = true;
  $("convSnaprefNote").textContent = $t("convertPage.noSnaprefTemplates");
})();

$("saveMode").textContent = PICK
  ? $t("convertPage.pickFolderHint")
  : $t("convertPage.noFolderSupport");

// ?src=<URL>: 파일 대신 URL에서 읽는다(HTTP Range로 텐서 단위 — 수 GB를 통째로 받지 않음)
let srcUrl = null;
if (params.get("src"))
  urlSource(new URL(params.get("src"), location.href).href).then(
    (s) => ((srcUrl = s), ($("convCkpt").disabled = true), ($("convStat").textContent = $t("convertPage.inputUrl", { name: s.name })), updateButton()),
    (e) => ($("convStat").textContent = $t("convertPage.srcFailed", { error: e.message })),
  );

// Turbo LoRA: 기본은 공식 LoRA를 Hugging Face에서 받아 쓰기(js/convert-run.js officialTurboLora), 직접 고른 파일도 된다
$("convLoraOfficialText").textContent = $t("convertPage.useOfficialLora", { label: TURBO_LORA.label, mb: (TURBO_LORA.size / 2 ** 20).toFixed(0) });
function updateButton() {
  const turbo = $("convTurbo").checked,
    pickFile = $("convLoraFile").checked;
  $("convLoraMode").hidden = !turbo;
  $("convLora").disabled = !turbo || !pickFile;
  $("btnConvert").disabled = !(srcUrl || $("convCkpt").files.length) || (turbo && pickFile && !$("convLora").files.length);
}
for (const id of ["convCkpt", "convLora", "convTurbo", "convLoraOfficial", "convLoraFile"]) $(id).addEventListener("change", updateButton);

async function tmpRoot(clear) {
  const root = await navigator.storage.getDirectory();
  if (clear) await root.removeEntry(TMP, { recursive: true }).catch(() => {});
  return root.getDirectoryHandle(TMP, { create: true });
}

async function showDownloads(dir, folders) {
  const box = $("outList");
  box.textContent = "";
  const links = [];
  for (const name of Object.values(folders)) {
    const sub = await dir.getDirectoryHandle(name);
    const g = document.createElement("div");
    g.className = "grp";
    g.textContent = $t("convertPage.saveAllHere", { name });
    box.appendChild(g);
    const entries = [];
    for await (const [n, h] of sub.entries()) if (h.kind === "file") entries.push([n, h]);
    entries.sort(([a], [b]) => a.localeCompare(b));
    for (const [n, h] of entries) {
      const f = await h.getFile();
      const a = document.createElement("a");
      a.href = URL.createObjectURL(f);
      a.download = n;
      a.textContent = `${n} (${(f.size / 2 ** 20).toFixed(f.size > 2 ** 20 ? 0 : 2)}MB)`;
      box.appendChild(a);
      links.push(a);
    }
  }
  const all = document.createElement("button");
  all.className = "secondary";
  all.textContent = $t("convertPage.downloadAll", { n: links.length });
  all.onclick = async () => {
    for (const a of links) {
      a.click();
      await new Promise((r) => setTimeout(r, 400));
    }
  };
  const clr = document.createElement("button");
  clr.className = "secondary";
  clr.textContent = $t("convertPage.clearTemp");
  clr.onclick = async () => {
    links.forEach((a) => URL.revokeObjectURL(a.href));
    await tmpRoot(true);
    await (await navigator.storage.getDirectory()).removeEntry(TMP).catch(() => {});
    box.textContent = $t("convertPage.tempCleared");
  };
  box.append(all, clr);
}

$("btnConvert").onclick = async () => {
  const ckpt = srcUrl || $("convCkpt").files[0],
    turbo = $("convTurbo").checked,
    lora = !turbo ? null : $("convLoraFile").checked ? $("convLora").files[0] : OFFICIAL_LORA;
  const folder = convertFolderName($("convName").value, ckpt.name);
  const stat = $("convStat"),
    bar = $("convBar");
  let dir;
  try {
    dir = PICK ? await window.showDirectoryPicker({ id: "anima-convert", mode: "readwrite" }) : await tmpRoot(true);
  } catch (e) {
    stat.textContent = e.name === "AbortError" ? $t("convertPage.folderPickCancelled") : $t("convertPage.folderOpenFailed", { error: e.message });
    return;
  }
  $("btnConvert").disabled = true;
  $("outList").textContent = "";
  try {
    const { meta, folders, skipped = [] } = await startConvert({
      dir, folder, ckpt, lora,
      webnn: $("convWebnn").checked,
      webnn8: $("convWebnn8").checked,
      snapref: $("convSnapref").checked,
      templateDir: TEMPLATE_DIR,
      onProgress: ({ frac, stage, seconds }) => {
        bar.style.width = frac * 100 + "%";
        stat.textContent = `${stage} ${(frac * 100) | 0}% (${seconds.toFixed(0)}s)`;
      },
    }).done;
    window.__convertResult = { meta, folders, skipped }; // 확인용
    // 템플릿이 서버에 없어 빠진 그래프(없어도 되는 것 — 그림체 모드 · 캐릭터 모드의 빠른 WebNN 그래프): 그 기능만 빠지고 나머지는 동작한다
    stat.textContent = $t("convertPage.done", { seconds: meta.seconds, v: Object.values(folders).join(", "), x: skipped.length ? $t("convertPage.snaprefSkipped", { n: skipped.length }) : "" });
    if (PICK) $("outList").textContent = $t("convertPage.saved", { name: dir.name, v: Object.values(folders).join(`, ${dir.name}/`) });
    else await showDownloads(dir, folders);
  } catch (e) {
    stat.textContent = $t("convertPage.failed", { error: e.message });
  } finally {
    updateButton();
  }
};
