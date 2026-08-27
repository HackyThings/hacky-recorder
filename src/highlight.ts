/**
 * Syntax colouring for the format viewer.
 *
 * Hand-written rather than a library: the page runs under `default-src 'self'`, so any
 * highlighter would have to be bundled, and the two formats that benefit need three or
 * four token classes between them. Every function is pure and returns HTML in which all
 * text content has been escaped, so the result can be assigned to `innerHTML` directly.
 */

export type Format = "markdown" | "srt" | "json";

export function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function span(cls: string, raw: string): string {
  return `<span class="${cls}">${escapeHtml(raw)}</span>`;
}

/**
 * One regex over the raw text, escaping each match as it is wrapped. Strings allow
 * backslash escapes so an embedded `\"` does not end them early. A string followed by a
 * colon is a key; the lookahead leaves the colon to be matched as punctuation.
 */
const JSON_TOKEN =
  /("(?:[^"\\]|\\.)*")(\s*(?=:))?|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)|\b(true|false|null)\b|([{}\[\]:,])/g;

export function highlightJson(text: string): string {
  let out = "";
  let last = 0;
  for (const match of text.matchAll(JSON_TOKEN)) {
    const index = match.index ?? 0;
    out += escapeHtml(text.slice(last, index));
    const [whole, str, keyGap, num, lit, punct] = match;
    if (str !== undefined) {
      out += span(keyGap !== undefined ? "tok-key" : "tok-string", str);
      out += escapeHtml(keyGap ?? "");
    } else if (num !== undefined) {
      out += span("tok-number", num);
    } else if (lit !== undefined) {
      out += span("tok-literal", lit);
    } else if (punct !== undefined) {
      out += span("tok-punct", punct);
    } else {
      out += escapeHtml(whole);
    }
    last = index + whole.length;
  }
  return out + escapeHtml(text.slice(last));
}

const SRT_TIME = /^\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}$/;

export function highlightSrt(text: string): string {
  return text
    .split("\n")
    .map((line) => {
      if (/^\d+$/.test(line)) return span("tok-index", line);
      if (SRT_TIME.test(line)) return span("tok-time", line);
      const colon = line.indexOf(": ");
      if (colon > 0) {
        return span("tok-speaker", line.slice(0, colon)) + escapeHtml(line.slice(colon));
      }
      return escapeHtml(line);
    })
    .join("\n");
}

export function highlight(format: Format, text: string): string {
  switch (format) {
    case "json":
      return highlightJson(text);
    case "srt":
      return highlightSrt(text);
    case "markdown":
      return escapeHtml(text);
  }
}
