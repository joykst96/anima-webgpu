// DOM 헬퍼와 화면 로그

const $ = (id) => document.getElementById(id);
// 줄을 덧붙인다. innerHTML += 는 매번 로그 전체를 다시 파싱하고 파일명 등을 HTML로 해석하므로 텍스트 노드로 추가.
const log = (msg, cls = "") => {
  const el = $("log");
  const line = document.createElement("span");
  if (cls) line.className = cls;
  line.textContent = msg;
  el.append(line, "\n");
  el.scrollTop = el.scrollHeight;
};

// 되돌릴 수 없는 일을 하기 전에 묻는다. ok 버튼을 눌러야만 true — 취소 · 닫기 · Esc는 모두 false.
function askDialog(dlg, okBtn, cancelBtn) {
  return new Promise((resolve) => {
    cancelBtn.onclick = () => dlg.close();
    okBtn.onclick = () => dlg.close("ok");
    dlg.addEventListener("close", () => resolve(dlg.returnValue === "ok"), { once: true });
    dlg.returnValue = "";
    dlg.showModal();
  });
}

export { $, askDialog, log };
