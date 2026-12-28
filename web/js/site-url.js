// config.js의 경로는 페이지가 있는 곳(web/) 기준이다. 워커에서는 상대 주소가 워커 파일 기준으로 풀리므로, 받기 전에 이것으로 온전한 주소를 만든다.
const SITE = new URL("../", import.meta.url);
export const siteUrl = (path) => new URL(path, SITE).href; // 온전한 주소를 주면 그대로
