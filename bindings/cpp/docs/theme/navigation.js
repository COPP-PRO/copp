// Keep the sidebar alive on disk as well as on the web. A file: document
// cannot fetch sibling HTML or push a different pathname into its history.
(() => {
  const embedded = parent !== window && window.name === "copp-content";
  const base = new URL(".", location.href).href;
  const page = location.pathname.split("/").pop() || "index.html";
  const valid = /^[\w~-]+\.html(?:#[\w.-]*)?$/;
  // All filters of a member index share one sidebar entry. Keep Doxygen's
  // original URLs and child positions for bookmarks and search results.
  const memberIndex = /^(namespacemembers|functions|globals)(?:_\w+)?\.html$/;
  const treePage = file => file.replace(/-members\.html$/, ".html").replace(memberIndex, "$1.html");
  const content = document.getElementById("doc-content");
  const root = document.documentElement;
  if (!content) return;

  // Excerpts inside a function or loop inherit its indentation from Doxygen.
  const hasExample = content.querySelector('details [id^="cpp_src_"]');
  if (hasExample) {
    for (const block of content.querySelectorAll(".fragment:not(details .fragment)")) {
      const lines = [...block.querySelectorAll(".line")].filter(line => line.textContent.trim());
      const indent = Math.min(...lines.map(line => line.textContent.search(/\S/)));
      if (!indent) continue;
      for (const line of lines) {
        if (line.firstChild?.nodeType === Node.TEXT_NODE) line.firstChild.deleteData(0, indent);
      }
    }
  }

  // Doxygen needs a separator after @ref. In Chinese, remove it before closing
  // punctuation so it cannot turn into a line break after an inline link.
  if (root.matches(":lang(zh)")) {
    for (const inline of content.querySelectorAll(".contents :is(a.el, span.tt)")) {
      const next = inline.nextSibling;
      if (next?.nodeType === Node.TEXT_NODE && !inline.closest(".fragment, pre")) {
        next.data = next.data.replace(/^\s+(?=[，。！？；：、）】》”’])/u, "");
      }
    }
  }

  // Keep the signature in a single code span, with just the callable name linked.
  for (const label of content.querySelectorAll(".textblock a.el > span.tt:only-child")) {
    if (label.childElementCount || label.closest(".fragment, pre")) continue;
    const call = /^(\{?)([\w:.]+)(\(.*\)\}?)$/.exec(label.textContent);
    if (!call) continue;
    const link = label.parentElement;
    link.replaceWith(label);
    link.textContent = call[2];
    label.replaceChildren(call[1], link, call[3]);
  }

  // Give long API names and source paths natural line breaks without changing copied text.
  for (const label of content.querySelectorAll(".textblock :is(.tt, a.el)")) {
    for (const node of [...label.childNodes]) {
      if (node.nodeType !== Node.TEXT_NODE || node.length < 16) continue;
      const parts = node.data.split(/(?<=::|\/|\()/);
      if (parts.length < 2) continue;
      node.replaceWith(parts[0], ...parts.slice(1).flatMap(part => [document.createElement("wbr"), part]));
    }
  }

  // Doxygen flattens each tree into rows with one spacer per level.
  // Connect parents to their first child, then siblings across descendants.
  if (page === "namespaces.html" || page === "annotated.html") {
    for (const table of content.querySelectorAll("table.directory")) {
      table.classList.add("copp-tree");
      const rows = Array.from(table.querySelectorAll("td.entry"), cell => cell.querySelectorAll(".spacer"));
      const previous = [];
      rows.forEach((levels, row) => {
        previous.length = levels.length;
        const depth = levels.length - 1;
        const start = previous[depth];
        if (start === undefined && depth > 0 && previous[depth - 1] !== undefined) {
          const parent = rows[previous[depth - 1]][depth - 1];
          // The spacer already has a fixed width. Its nonbreaking space
          // would shift the horizontal connector by one character.
          parent.replaceChildren();
          parent.classList.add("guide-parent");
          levels[depth].classList.add("guide-up");
        } else if (start !== undefined) {
          rows[start][depth].classList.add("guide-down");
          for (let i = start + 1; i < row; i++) rows[i][depth].classList.add("guide-through");
          levels[depth].classList.add("guide-up");
        }
        previous[depth] = row;
      });
    }
  }

  const zh = root.lang.startsWith("zh");
  // Only article examples get an end control. The outline uses its own details.
  for (const summary of content.querySelectorAll(".contents .textblock details > summary")) {
    const example = summary.parentElement;
    const close = document.createElement("button");
    close.type = "button";
    close.className = "copp-collapse-example";
    close.textContent = zh ? "收起示例" : "Collapse example";
    close.setAttribute("aria-label", close.textContent + " · " + summary.textContent.trim());
    close.addEventListener("click", () => {
      example.open = false;
      summary.focus({ preventScroll: true });
      summary.scrollIntoView({ block: "start" });
    });
    example.append(close);
  }
  // Add controls after Doxygen has copied the headings into the page outline.
  window.addEventListener("load", () => {
    if (!hasExample) return;
    let row = content.querySelector(".header .title");
    for (const item of content.querySelectorAll(".contents h1.doxsection, .contents details")) {
      if (item.matches("h1")) {
        row = item;
        continue;
      }
      // Only the complete, visible example in this section is eligible.
      const source = item.querySelector('[id^="cpp_src_"]');
      const example = item.querySelector("summary")?.textContent.match(/\b[\w-]+\.cpp\b/)?.[0];
      if (!row || !example || source?.id !== "cpp_src_" + example.slice(0, -4)) continue;
      const lines = item.querySelectorAll(".fragment .line");
      if (!lines.length) continue;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "copp-copy-example";
      button.setAttribute("aria-live", "polite");
      const label = (zh ? "复制完整示例 " : "Copy full example ") + example;
      button.textContent = label;
      let reset;
      button.addEventListener("click", async () => {
        const code = Array.from(lines, line => line.textContent.replace(/^ $/, "")).join("\n") + "\n";
        let copied = false;
        try {
          await navigator.clipboard.writeText(code);
          copied = true;
        } catch {
          // Local files and embedded pages may lack Clipboard API access.
          const field = document.createElement("textarea");
          field.value = code;
          field.style.cssText = "position:fixed;left:-10000px;top:0";
          document.body.append(field);
          field.select();
          try { copied = document.execCommand("copy"); } catch { /* denied */ }
          field.remove();
          button.focus({ preventScroll: true });
        }
        button.textContent = copied ? (zh ? "已复制 " : "Copied ") + example
                                    : (zh ? "复制失败，请检查剪贴板权限" : "Copy failed. Check clipboard access.");
        clearTimeout(reset);
        reset = setTimeout(() => { button.textContent = label; }, 2200);
      });
      row.classList.add("copp-example-heading");
      row.append(button);
    }
  });
  const members = memberIndex.test(page);
  if (members || page === "classes.html") {
    const body = content.querySelector(".contents");
    const alphabet = document.createElement("nav");
    alphabet.className = "copp-alphabet";
    alphabet.setAttribute("aria-label", zh ? "按首字母跳转" : "Jump to letter");
    if (members) {
      const heading = document.createElement("h1");
      const filters = document.createElement("nav");
      filters.className = "copp-member-filters";
      filters.setAttribute("aria-label", zh ? "成员类别" : "Member categories");
      for (const [, , rows] of window.NAVTREE[0][2]) {
        if (!Array.isArray(rows)) continue;
        const category = rows.find(([, file]) => file === treePage(page));
        if (!Array.isArray(category?.[2])) continue;
        heading.textContent = category[0];
        for (const [name, file] of category[2]) {
          const link = document.createElement("a");
          link.href = file;
          link.textContent = name;
          if (file === page) {
            link.setAttribute("aria-current", "page");
            const suffix = page === treePage(page) ? "" : " - " + name;
            document.title = document.title.replace(/^(.*?:\s*).*/, (_, prefix) => prefix + category[0] + suffix);
          }
          filters.append(link);
        }
        break;
      }
      if (!heading.textContent) heading.textContent = document.title.replace(/^.*?:\s*/, "");
      body.querySelector(".textblock")?.replaceWith(heading, filters);
      // Each original scope link targets a specific member. Give same-named
      // members in different scopes separate, directly linkable rows.
      for (const list of body.querySelectorAll(":scope > ul")) {
        const rows = document.createDocumentFragment();
        for (const item of list.children) {
          const name = item.firstChild.textContent.replace(/\s*:\s*$/, "");
          for (const link of item.querySelectorAll("a.el")) {
            const row = document.createElement("li");
            const scope = link.cloneNode(true);
            scope.hash = "";
            link.textContent = name;
            link.setAttribute("aria-label", scope.textContent + "::" + name);
            row.append(link, scope);
            rows.append(row);
          }
        }
        if (rows.childElementCount) {
          list.className = "copp-members";
          list.replaceChildren(rows);
        }
      }
    }
    for (const anchor of body.querySelectorAll('h3 > a[id^="index_"], .alphachar > a[id^="letter_"]')) {
      const label = anchor.parentElement;
      const link = document.createElement("a");
      link.href = "#" + anchor.id;
      link.textContent = label.textContent.replace(/^- | -$/g, "").toUpperCase();
      alphabet.append(link);
      label.id = anchor.id;
      label.textContent = link.textContent;
      label.className = "copp-letter";
    }
    if (alphabet.childElementCount || members) {
      body.querySelectorAll(":scope > .qindex, :scope > br").forEach(node => node.remove());
    }
    if (alphabet.childElementCount) {
      body.querySelector(".classindex, .copp-letter").before(alphabet);
      new ResizeObserver(() => {
        body.style.setProperty("--index-offset", alphabet.offsetHeight + "px");
      }).observe(alphabet);
    }
  }
  const title = document.title;
  const side = document.getElementById("side-nav");
  side.dataset.caption = zh ? "文档目录" : "Documentation";
  // Doxygen omits the panel on the main page. Supply the same container
  // before its DOMContentLoaded handler builds the outline from the headings.
  if (page === "index.html" && !document.getElementById("page-nav") &&
      content.querySelector(".doxsection")) {
    content.insertAdjacentHTML("afterend", `
      <div id="page-nav" class="page-nav-panel">
        <div id="page-nav-resize-handle"></div>
        <div id="page-nav-tree"><div id="page-nav-contents"></div></div>
      </div>`);
  }
  const outline = document.getElementById("page-nav-contents");
  const panel = document.getElementById("page-nav");
  const apiPage = /^(?:(?:class|struct|union|namespace)\w+|\w+_8(?:hpp|cpp))\.html$/.test(page) &&
    !!content.querySelector("table.memberdecls");

  // A member's definitions can be separated by other members. Follow the
  // permalinks in document order, including when entering via a deep link.
  function indexOverloads({ link, name, declarations, definitions }) {
    const count = definitions.length || declarations.size;
    if (definitions.length) link.href = "#" + definitions[0].id;
    if (count < 2) return;
    const counter = document.createElement("span");
    counter.className = "copp-overload-count";
    link.append(counter);
    function pointTo(anchor, position, target) {
      const label = "[" + (position + 1) + "/" + count + "]";
      const action = zh ? "跳到第 " + (target + 1) + " 个重载" : "Go to overload " + (target + 1);
      anchor.href = definitions.length ? "#" + definitions[target].id : declarations.values().next().value;
      anchor.title = action;
      anchor.setAttribute("aria-label", name + " " + label + " · " + action);
      if (anchor === link) counter.textContent = label;
    }
    // A header or inherited-member list can point to a different page.
    // That page owns the detailed definitions and takes over the cycle.
    pointTo(link, 0, 0);
    definitions.forEach((section, index) => {
      const next = (index + 1) % count;
      section.selectOverload = active => pointTo(link, active ? index : 0, active ? next : 0);
      const number = section.heading.querySelector(".overload");
      if (!number) return;
      const jump = document.createElement("a");
      jump.textContent = number.textContent;
      pointTo(jump, index, next);
      number.replaceChildren(jump);
    });
  }

  // Enumerators have row anchors rather than member headings. Keep each
  // value under its own enum, even when two enums use the same name.
  function indexEnumerators(section, sections) {
    const fields = section.heading.nextElementSibling?.querySelectorAll("td.fieldname > a[id]");
    if (!fields?.length) return;
    const values = document.createElement("details");
    values.name = "copp-api-enums";
    const summary = document.createElement("summary");
    section.link.replaceWith(values);
    summary.append(section.link);
    values.append(summary);
    for (const field of fields) {
      const link = document.createElement("a");
      link.href = "#" + field.id;
      link.textContent = field.parentElement.textContent.trim();
      values.append(link);
      sections.push({ link, id: field.id, heading: field.closest("tr") });
    }
  }

  // Use the declaration tables once. The detail sections supply the order
  // and anchors of overloads, not a second set of entries in the outline.
  function apiOutline(allMembers) {
    const groups = document.createDocumentFragment();
    const targets = new Map();
    const sections = [];
    const details = content.querySelectorAll("h2.memtitle .permalink a[href^='#']");
    for (const table of content.querySelectorAll("table.memberdecls")) {
      const header = table.querySelector("h2.groupheader");
      if (!header) continue;
      const group = document.createElement("details");
      group.name = "copp-api-sections";
      const summary = document.createElement("summary");
      const label = header.textContent.trim();
      summary.textContent = zh ? label.replace(/^(静态 )?Public /, (_, prefix) => prefix ? "静态" : "") : label;
      group.append(summary);
      const names = new Map();
      for (const cell of table.querySelectorAll("td.memItemRight")) {
        const member = cell.querySelector("a.el[href]");
        if (!member) continue;
        const name = member.textContent.trim();
        const href = member.getAttribute("href");
        // A file can list the same short name from different namespaces.
        const key = href.split("#")[0] + "#" + name;
        let entry = names.get(key);
        if (!entry) {
          const link = document.createElement("a");
          link.href = href;
          link.textContent = name;
          group.append(link);
          entry = { link, name, declarations: new Set(), definitions: [] };
          names.set(key, entry);
        }
        entry.declarations.add(href);
        targets.set(href, entry);
      }
      if (names.size) {
        summary.dataset.count = names.size;
        groups.append(group);
      }
    }
    for (const anchor of details) {
      const entry = targets.get(anchor.hash);
      if (!entry) continue;
      const section = { link: entry.link, id: anchor.hash.slice(1), heading: anchor.closest("h2") };
      entry.definitions.push(section);
      sections.push(section);
      indexEnumerators(section, sections);
    }
    for (const entry of new Set(targets.values())) indexOverloads(entry);
    if (!groups.childElementCount) return null;
    if (groups.childElementCount === 1) groups.firstElementChild.open = true;
    const description = content.querySelector("a#details + h2.groupheader");
    if (description?.nextElementSibling?.matches(".textblock") && description.nextElementSibling.textContent.trim()) {
      const link = document.createElement("a");
      link.href = "#details";
      link.textContent = description.textContent.trim();
      groups.prepend(link);
      sections.unshift({ link, id: "details", heading: description });
    }
    if (allMembers) groups.append(allMembers);
    outline.classList.add("copp-api");
    outline.replaceChildren(groups);
    return sections;
  }

  let selectSection;
  if (outline && panel) {
    const tree = outline.parentElement;
    const local = document.createElement("details");
    local.id = "copp-outline";
    const summary = document.createElement("summary");
    summary.textContent = apiPage ? (zh ? "成员目录" : "Members") : (zh ? "本页目录" : "On this page");
    local.append(summary);
    const heading = content.querySelector(".header");
    const name = heading?.querySelector(".title")?.textContent.trim();
    panel.dataset.caption = apiPage ? summary.textContent : [summary.textContent, name].filter(Boolean).join(" · ");
    document.addEventListener("DOMContentLoaded", () => {
      // Doxygen copies heading markup into the outline. In compact mode the
      // copy precedes the heading and would capture links to the same id.
      outline.querySelectorAll("a.anchor[id]").forEach(anchor => anchor.removeAttribute("id"));
      // On a restored #/ route Doxygen may derive the filename from the hash.
      const allMembers = outline.querySelector("a.noscroll");
      if (allMembers && /^(class|struct|union)\w+\.html$/.test(page)) {
        allMembers.href = page.replace(/\.html$/, "-members.html");
      }
      const apiSections = apiPage && apiOutline(allMembers);
      const sections = apiSections || [];
      if (!apiSections) {
        for (const link of outline.querySelectorAll(".item > a[href^='#']")) {
          const id = link.hash.slice(1);
          const anchor = document.getElementById(id);
          if (anchor) sections.push({ link, id, heading: anchor.closest(".doxsection") || anchor });
        }
      }
      if (!sections.length) {
        if (apiSections || allMembers) return;
        panel.hidden = true;
        local.hidden = true;
        return;
      }

      // Several headings can share the same final scroll position. Keep an
      // explicit selection until the reader moves, even on a one-screen page.
      let current, selected, position;
      selectSection = id => {
        selected = sections.find(s => s.id === id);
        if (apiSections && selected) {
          for (let node = selected.link.parentElement; node && node !== outline; node = node.parentElement) {
            if (node.tagName === "DETAILS") node.open = true;
          }
        }
        position = content.scrollTop;
        followScroll();
      };
      function followScroll() {
        const top = content.scrollTop;
        if (Math.abs(top - position) > 1) selected = null;
        const height = content.clientHeight;
        const remaining = content.scrollHeight - height - top;
        // Move the reading line down near the end, so short sections get a
        // turn before the last heading reaches the bottom of the viewport.
        const line = content.getBoundingClientRect().top +
          Math.max(24, height - 2 * remaining);
        const visible = sections.filter(s => s.heading.getClientRects().length);
        const next = selected || (top > 0 && remaining <= 1 ? visible.at(-1) :
          visible.findLast(s => s.heading.getBoundingClientRect().top <= line && top > 0) ||
          (apiSections ? null : visible[0]));
        if (next === current) return;
        current?.selectOverload?.(false);
        current?.link.removeAttribute("aria-current");
        current = next;
        if (!current) return;
        current.selectOverload?.(true);
        current.link.setAttribute("aria-current", "location");
        if (!panel.classList.contains("compact") && current.link.getClientRects().length) {
          current.link.scrollIntoView({ block: "nearest" });
        }
      }
      content.addEventListener("scroll", followScroll, { passive: true });
      new ResizeObserver(followScroll).observe(content.querySelector(".contents") || content);
      selectSection(location.hash.slice(1));
    });
    // The embedded pane already excludes the 335px sidebar.
    const narrow = matchMedia(embedded ? "(max-width: 879px)" : "(max-width: 1214px)");
    function placeOutline() {
      panel.classList.toggle("compact", narrow.matches);
      if (narrow.matches) {
        if (heading) heading.after(local);
        else content.prepend(local);
        local.append(outline);
      } else {
        tree.append(outline);
        local.remove();
      }
    }
    outline.addEventListener("click", event => {
      const link = event.target.closest(".item > a[href^='#'], .copp-api a[href^='#']");
      if (!link || event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      event.stopPropagation();
      local.open = false;
      const target = page + link.hash;
      if (embedded) parent.postMessage({ page: target }, "*");
      else navigate(target);
    }, true);
    narrow.addEventListener("change", placeOutline);
    placeOutline();
  }

  const links = document.createElement("nav");
  links.id = "copp-links";
  links.setAttribute("aria-label", zh ? "外部链接" : "External links");
  for (const [label, url] of [
    [zh ? "COPP 官网" : "COPP website", zh ? "https://copp.pro/zh/" : "https://copp.pro/"],
    [zh ? "教程与文档" : "Tutorials & docs", zh ? "https://docs.copp.pro/index-zh.html" : "https://docs.copp.pro/"],
  ]) {
    const link = document.createElement("a");
    link.href = url;
    link.textContent = label;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    links.append(link);
  }
  const desktop = matchMedia("(min-width: 768px)");

  function jump(id) {
    const anchor = document.getElementById(id);
    const details = anchor?.closest("details");
    if (details) details.open = true;
    if (id) (details || anchor?.closest(".doxsection") || anchor)?.scrollIntoView();
    else content.scrollTop = 0;
    selectSection?.(id);
  }

  document.addEventListener("click", event => {
    if (event.defaultPrevented || event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    const a = event.target.closest("a[href]");
    // Doxygen sets target="_self" on directory entries. In the content pane
    // these must go through the same outer history as ordinary API links.
    if (!a || a.hasAttribute("download") || typeof a.href !== "string") return;
    if (a.target && !/^_(self|parent)$/i.test(a.target)) return;
    if (!a.href.startsWith(base)) {
      if (embedded && /^https?:$/.test(a.protocol)) a.target = "_top";
      return;
    }
    const target = a.href.slice(base.length);
    if (!valid.test(target)) return;
    if (a.closest("#nav-tree .label") && /^cpp_\w+\.html$/.test(target)) {
      a.closest(".item:not(.page-only)")?.querySelector(".arrowhead.closed")?.closest("a")?.click();
    }
    // Leave the document's own section links to Doxygen.
    if (!embedded && target.startsWith(page + "#") && !location.hash.startsWith("#/")) return;
    event.preventDefault();
    if (embedded) parent.postMessage({ page: target }, "*");
    else navigate(target);
  });

  if (embedded) {
    root.classList.add("content-only");
    window.addEventListener("message", event => {
      if (event.source !== parent) return;
      if (typeof event.data?.dark === "boolean") {
        root.classList.toggle("dark-mode", event.data.dark);
        root.classList.toggle("light-mode", !event.data.dark);
        // The pane may be narrow even when the outer sidebar is visible.
        if (event.data.sidebar) links.remove();
        else if (!links.isConnected) content.append(links);
      }
      if (typeof event.data?.anchor === "string") jump(event.data.anchor);
    });
    // Doxygen loads the page's index asynchronously, independently of MathJax.
    window.addEventListener("load", () => {
      const owner = treePage(page);
      const index = window.NAVTREEINDEX?.findLastIndex(start => start <= owner);
      const path = window["NAVTREEINDEX" + index]?.[owner];
      if (path?.length) parent.postMessage({ path }, "*");
    });
    document.addEventListener("DOMContentLoaded", async () => {
      try {
        await window.MathJax?.startup?.promise;
      } finally {
        parent.postMessage({ title }, "*");
      }
    });
    return;
  }

  // Doxygen builds branches lazily. A chapter has a separate data script
  // or an inline list of subpages. A list of section anchors is a leaf.
  const chapters = new Set(window.NAVTREE[0][2]
    .filter(([, file, children]) => file.startsWith("cpp_") &&
      (typeof children === "string" || children?.some(([, url]) => !url.includes("#"))))
    .map(([, file]) => file));
  // Only the three API roots are toggles. Member categories are ordinary
  // pages with their own in-page filters, even on small screens.
  for (const entry of window.NAVTREE[0][2]) {
    const [, file, children] = entry;
    if (!Array.isArray(children) || children[0]?.[1] !== file) continue;
    if (file === "annotated.html") {
      entry[0] = zh ? "类与结构体" : "Classes and structs";
      for (const child of children) {
        if (child[1] === "annotated.html") child[0] = zh ? "按命名空间浏览" : "Browse by namespace";
        if (child[1] === "classes.html") child[0] = zh ? "按名称浏览" : "Browse by name";
      }
    }
    entry[1] = null;
  }

  // Preserve Doxygen's child indices for deep links. The namespace list
  // follows namespaces, the class list follows types and the file list
  // follows folders. Each API page owns the index of its members.
  const namespaceBranches = window.coppNamespaceBranches && new Set(window.coppNamespaceBranches);
  function markPage(node, item, file) {
    // The invisible project root also links to index.html. Its children
    // are the entire sidebar, so only classify entries below that root.
    if (!file || node.parentElement?.parentElement === tree) return;
    if (file === "javascript:void(0)" && item.querySelector(".label a.nolink")) {
      node.classList.add("copp-api-root");
      if (!node.previousElementSibling?.classList.contains("copp-api-root")) {
        node.dataset.caption = zh ? "API 参考" : "API reference";
      }
      return;
    }
    if (memberIndex.test(file)) {
      item.classList.add("page-only");
      return;
    }
    if (namespaceBranches && file === "namespaces.html") node.classList.add("copp-namespaces");
    const inNamespaces = node.closest(".copp-namespaces");
    const type = /^(?:class|struct|union)\w+\.html$/.test(file) && file !== "classes.html";
    if (inNamespaces && type) node.hidden = true;
    const namespaceLeaf = inNamespaces && file !== "namespaces.html" &&
      /^namespace\w+\.html$/.test(file) && !namespaceBranches.has(file);
    if (type || /_8(?:cpp|hpp)\.html$/.test(file) ||
        namespaceLeaf ||
        (/^(index|cpp_\w+)\.html$/.test(file) && !chapters.has(file))) {
      item.classList.add("page-only");
    }
  }

  const tree = document.getElementById("nav-tree-contents");
  const viewport = document.getElementById("nav-tree");
  let opening;
  tree.addEventListener("click", event => {
    const item = event.target.closest(".item");
    if (!item || event.button) return;
    const link = event.target.closest("a");
    if (!link) {
      item.querySelector(".label a.nolink")?.click();
      return;
    }
    if (link.matches(".label a:not(.nolink)")) return;
    opening = item.querySelector(".arrowhead.closed");
  }, true);

  // A list near the bottom can open entirely below the viewport. Scroll
  // only as far as needed, keeping the parent visible for very long lists.
  function showChildren(item) {
    const bounds = viewport.getBoundingClientRect();
    const bottom = item.nextElementSibling.getBoundingClientRect().bottom;
    const room = item.getBoundingClientRect().top - bounds.top;
    viewport.scrollTop += Math.max(0, Math.min(bottom - bounds.bottom, room));
  }

  function closeApiSiblings(arrow) {
    const node = arrow.closest("li");
    if (!node?.closest(".copp-api-root")) return;
    for (const other of node.parentElement.children) {
      if (other === node || !other.closest(".copp-api-root")) continue;
      other.firstElementChild.querySelector(".arrowhead.opened")?.closest("a")?.click();
    }
  }

  new MutationObserver(records => {
    for (const { addedNodes, target, attributeName } of records) {
      if (attributeName === "class") {
        if (target.classList.contains("opened")) closeApiSiblings(target);
        if (target === opening && target.classList.contains("opened")) {
          opening = null;
          showChildren(target.closest(".item"));
        }
        continue;
      }
      for (const node of addedNodes) {
        if (node.nodeName !== "LI") continue;
        const item = node.firstElementChild;
        const file = item.querySelector(".label a")?.getAttribute("href");
        markPage(node, item, file);
      }
      // Keep a direct section link selected on its containing page.
      if (target.id !== "selected") continue;
      const index = target.closest(".page-only + ul")?.previousElementSibling;
      if (index && memberIndex.test(index.querySelector(".label a")?.getAttribute("href"))) {
        selectItem(index);
        continue;
      }
      const section = target.querySelector('.label a[href*="#"]');
      if (!section) {
        // A direct visit can select an item far below the fold before
        // Doxygen has finished animating the newly loaded branch.
        if (attributeName === "id") target.scrollIntoView({ block: "nearest" });
        continue;
      }
      const owner = section.closest('li:has(> .item .label a[href$=".html"])')?.firstElementChild;
      if (!owner) continue;
      target.classList.remove("selected");
      target.removeAttribute("id");
      owner.classList.add("selected");
      owner.id = "selected";
    }
    if (waitingFor) revealPage();
  }).observe(tree, { childList: true, subtree: true, attributeFilter: ["id", "class"] });

  let frame;
  let pagePath;
  let waitingFor;

  function selectItem(item) {
    opening = null;
    if (!item.classList.contains("selected")) {
      tree.querySelectorAll(".selected").forEach(current => {
        current.classList.remove("selected");
        current.removeAttribute("id");
      });
      item.classList.add("selected");
      item.id = "selected";
    }
    item.scrollIntoView({ block: "nearest" });
  }

  // Each index addresses a child of the previous node. Resume from the
  // observer when Doxygen inserts a branch loaded from a separate script.
  function revealPage() {
    let node = tree.querySelector(":scope > ul > li");
    if (!node) {
      waitingFor = tree;
      return;
    }
    for (const index of pagePath) {
      if (node.firstElementChild.classList.contains("page-only")) break;
      if (node !== waitingFor) {
        node.firstElementChild.querySelector(".arrowhead.closed")?.closest("a")?.click();
      }
      const child = node.querySelector(":scope > ul")?.children[index];
      if (!child) {
        waitingFor = node;
        return;
      }
      node = child;
    }
    waitingFor = null;
    selectItem(node.firstElementChild);
  }

  function navigate(target) {
    const [file, anchor] = target.split("#");
    const hash = file === page ? (anchor ? "#" + anchor : "") : "#/" + target;
    if (location.hash !== hash) location.hash = hash;
    else show();
  }

  function syncFrame() {
    const dark = document.getElementById("theme-toggle").getAttribute("aria-pressed") === "true";
    frame?.contentWindow.postMessage({ dark, sidebar: desktop.matches }, "*");
  }

  function placeLinks() {
    (desktop.matches ? side : content).append(links);
    syncFrame();
  }
  desktop.addEventListener("change", placeLinks);
  placeLinks();

  function show() {
    const target = location.hash.slice(2);
    if (!location.hash.startsWith("#/") || !valid.test(target)) {
      frame?.remove();
      document.querySelector("iframe.active-page")?.remove();
      frame = null;
      pagePath = waitingFor = null;
      document.title = title;
      jump(location.hash.slice(1));
      return;
    }
    const [file, anchor = ""] = target.split("#");
    if (frame?.src !== base + file) {
      // Keep the last page visible while the new one typesets. Drop stale requests.
      if (frame && !frame.title) frame.remove();
      pagePath = waitingFor = null;
      frame = document.createElement("iframe");
      frame.name = "copp-content";
      frame.src = file;
      document.body.append(frame);
    } else if (frame.title) {
      frame.contentWindow.postMessage({ anchor }, "*");
    }
    if (pagePath) return revealPage();
    const owner = treePage(file);
    const selected = [...tree.querySelectorAll(".label a")].find(a =>
      (a.href === base + target || a.href === base + owner) && a.getClientRects().length);
    if (selected) selectItem(selected.closest(".item"));
  }

  window.addEventListener("message", event => {
    if (!frame) return;
    // The old pane stays visible until the next page finishes typesetting.
    // A second click there supersedes the pending navigation.
    if (typeof event.data?.page === "string" && valid.test(event.data.page)) {
      if (event.source === document.querySelector("iframe.active-page")?.contentWindow) navigate(event.data.page);
      return;
    }
    if (event.source !== frame.contentWindow) return;
    if (Array.isArray(event.data?.path)) {
      pagePath = event.data.path;
      revealPage();
    }
    if (typeof event.data?.title === "string") {
      // A reload can announce a new title from the already visible pane.
      const previous = document.querySelector("iframe.active-page");
      if (previous !== frame) previous?.remove();
      document.title = frame.title = event.data.title;
      syncFrame();
      frame.className = "active-page";
      show();
    }
  });
  document.getElementById("theme-toggle").addEventListener("click", syncFrame);
  window.addEventListener("hashchange", event => {
    if (location.hash.startsWith("#/")) event.stopImmediatePropagation();
    show();
  }, true);
  // Let Doxygen finish selecting its initial node before restoring a deep link.
  if (location.hash.startsWith("#/") || location.hash.startsWith("#cpp_src_")) {
    window.addEventListener("load", show, { once: true });
  }
})();
