"use strict";

// Support a small Markdown subset using text nodes only. Model output must
// never be parsed as HTML, executable markup, or arbitrary links.
function appendInlineText(parent, text) {
  const pattern = /\*\*([^*]+)\*\*/g;
  let position = 0;
  for (const match of text.matchAll(pattern)) {
    parent.append(document.createTextNode(text.slice(position, match.index)));
    const strong = document.createElement("strong");
    strong.textContent = match[1];
    parent.append(strong);
    position = match.index + match[0].length;
  }
  parent.append(document.createTextNode(text.slice(position)));
}

export function formatAssistantResponse(container, text) {
  container.replaceChildren();
  container.classList.add("formatted");
  let paragraph = [];
  let list = null;
  let listType = "";
  const flush = () => {
    if (!paragraph.length) return;
    const block = document.createElement("p");
    appendInlineText(block, paragraph.join("\n"));
    container.append(block);
    paragraph = [];
  };
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) { flush(); list = null; continue; }
    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    const boldHeading = line.match(/^\*\*([^*]+)\*\*:?$/);
    if (heading || boldHeading) {
      flush(); list = null;
      const block = document.createElement(heading && heading[1].length > 3 ? "h4" : "h3");
      appendInlineText(block, heading ? heading[2] : boldHeading[1]);
      container.append(block);
      continue;
    }
    if (/^(?:-{3,}|\*{3,}|_{3,})$/.test(line)) {
      flush(); list = null; container.append(document.createElement("hr")); continue;
    }
    const bullet = line.match(/^[-*+]\s+(.+)$/);
    const numbered = line.match(/^(\d+)[.)]\s+(.+)$/);
    if (bullet || numbered) {
      flush();
      const type = numbered ? "ol" : "ul";
      if (!list || listType !== type) {
        list = document.createElement(type);
        if (numbered) list.start = Number(numbered[1]);
        listType = type;
        container.append(list);
      }
      const item = document.createElement("li");
      appendInlineText(item, numbered ? numbered[2] : bullet[1]);
      list.append(item);
      continue;
    }
    list = null;
    paragraph.push(line);
  }
  flush();
}
