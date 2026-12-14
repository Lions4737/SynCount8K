/* SynCount8K-specific gallery and result controls. All content is local. */
(() => {
  "use strict";
  const $ = (sel, node = document) => node.querySelector(sel);
  const all = (sel, node = document) => [...node.querySelectorAll(sel)];

  for (const block of all("[data-switcher]")) {
    const options = all("button[aria-controls]", block);
    options.forEach((option, index) => {
      option.addEventListener("click", () => {
        for (const button of options) {
          const active = button === option;
          button.setAttribute("aria-pressed", active);
          document.getElementById(button.getAttribute("aria-controls")).hidden = !active;
        }
      });
      option.addEventListener("keydown", e => {
        if (!["ArrowRight", "ArrowLeft"].includes(e.key)) return;
        e.preventDefault();
        const dir = e.key === "ArrowRight" ? 1 : -1;
        const next = options[(index + dir + options.length) % options.length];
        next.focus();
        next.click();
      });
    });
  }

  const dialog = $("#viewer"), title = $("#view-title"), body = $("#view-body");
  function open(kind, label, ...children) {
    dialog.dataset.kind = kind;
    title.textContent = label;
    body.replaceChildren(...children);
    if (!dialog.open) dialog.showModal();
    dialog.scrollTop = 0;
  }
  all(".enlarge").forEach(button => button.addEventListener("click", () => {
    if (button.matches(".table-zoom")) {
      const sheet = button.closest(".results-sheet").cloneNode(true);
      $(".table-zoom", sheet).replaceWith($("img", sheet));
      all("[data-field]", sheet).forEach(el => {el.removeAttribute("data-field"); el.removeAttribute("tabindex");});
      open("table", button.dataset.caption, sheet);
      body.scrollLeft = 0;
      return;
    }
    const photo = $(".photo", button);
    if (photo) {
      const copy = photo.cloneNode(true);
      $("img", copy).loading = "eager";
      open("example", button.dataset.caption, copy);
      return;
    }
    const image = $("img", button).cloneNode(true);
    image.loading = "eager";
    const kind = button.classList.contains("paper-teaser") ? "teaser" : "single";
    open(kind, button.dataset.caption, image);
    body.scrollLeft = 0;
  }));
  $("#paper")?.addEventListener("click", () => {
    const content = $("#paper-overview").content.cloneNode(true);
    $(".paper-abstract", content).append($("#abstract .prose p").cloneNode(true));
    open("paper", document.title, content);
  });
  $(".close-view").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", event => {
    if (event.target !== dialog) return;
    const bounds = dialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right ||
        event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
  });
  dialog.addEventListener("close", () => body.replaceChildren());
})();
