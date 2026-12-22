// The search box on the glossary and the error finder, and the checklist that remembers its ticks.
{
  const box = $("[data-search]"), items = $$(box.dataset.search);
  box.oninput = () => {
    const words = box.value.toLowerCase().split(/\s+/).filter(Boolean); let n = 0;
    for (const el of items) { const text = el.textContent.toLowerCase(); el.hidden = !words.every(w => text.includes(w)); n += !el.hidden; }
    $("#find-out").textContent = !words.length ? "" : n ? `${n} found` : "Nothing found. Try one shorter word.";
  };
  const boxes = $$("#steps10 input"), KEY = "workshop-checklist";
  if (boxes.length) {
    let saved = ""; try { saved = localStorage.getItem(KEY) || ""; } catch {}
    const save = () => { try { localStorage.setItem(KEY, boxes.map(b => +b.checked).join("")); } catch {} };
    boxes.forEach((b, i) => { b.checked = saved[i] === "1"; b.onchange = save; });
    $("#untick").onclick = () => { boxes.forEach(b => b.checked = false); save(); };
  }
}
