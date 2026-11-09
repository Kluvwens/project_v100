// Tiny static file server for the compare pages in outputs/ (used by .claude/launch.json, so the app's browser pane can
// script-test them: file:// pages cannot be). node serve-page.js FOLDER PORT; "/" serves compare.html.
const http = require("http"), fs = require("fs"), path = require("path");
const root = process.argv[2], port = +process.argv[3];
const types = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".jpg": "image/jpeg", ".png": "image/png", ".mp4": "video/mp4"};
http.createServer((q, r) => {
  const p = path.join(root, decodeURIComponent(q.url.split("?")[0]).replace(/^\/+/, "") || "compare.html");
  if (!p.startsWith(root)) return r.writeHead(403).end();
  fs.readFile(p, (e, d) => e ? r.writeHead(404).end() : r.writeHead(200, {"Content-Type": types[path.extname(p)] || "application/octet-stream"}).end(d));
}).listen(port, "127.0.0.1");
