// Shared by every page: session list, links, header and footer.
const REPO = "CLDiego/uom_fse_dl_workshop", BRANCH = "dev-v2";
const PRE = {n:0, id:"pre-read", color:"violet-2", name:"Before the workshop", note:"Python, NumPy, Pandas and the main ideas. About an hour", file:"Python_refresher"};
const SESSIONS = [
  {n:1, id:"pytorch",      day:1, time:"12:15 – 13:15", color:"orange", name:"PyTorch through real data",   note:"Tensors, autograd, data pipelines, GPUs", file:"Intro_to_pytorch"},
  {n:2, id:"neural-networks", day:1, time:"13:15 – 14:15", color:"blue", name:"Neural networks on airfoil noise", note:"From linear regression to MLPs", file:"Artificial_neural_networks"},
  {n:3, id:"training",     day:1, time:"14:30 – 15:45", color:"green",  name:"The modern training loop",    note:"Anomaly detection in heart sounds", file:"Training_neural_networks"},
  {n:4, id:"ai-coding",    day:1, time:"16:00 – 16:45", color:"paper",  name:"AI-assisted coding for research", note:"Approved tools, prompting, verifying generated code", file:"AI_Assisted_Coding"},
  {n:5, id:"cnn",          day:2, time:"12:10 – 13:25", color:"ink",    name:"CNNs for engineering images", note:"Steel-defect classification", file:"Convolutional_Neural_Networks"},
  {n:6, id:"segmentation", day:2, time:"13:40 – 14:55", color:"pink",   name:"Transfer learning for segmentation", note:"Crack segmentation with pretrained encoders", file:"Transfer_Learning"},
  {n:7, id:"attention",    day:2, time:"15:10 – 16:25", color:"blue",   name:"Attention, Vision Transformers and foundation models", note:"Few labels, or none", file:"Attention_and_Foundation_Models"},
];
const session = n => n ? SESSIONS[n - 1] : PRE;                    // number 0 is the pre-read
const ROOT = document.documentElement.dataset.root || "";       // "" on the home page, "../" one folder down
const notebook = s => `SE0${s.n}_CA_${s.file}.ipynb`;
const LINKS = {
  colab: s => `https://colab.research.google.com/github/${REPO}/blob/${BRANCH}/${notebook(s)}`,
  github: s => `https://github.com/${REPO}/blob/${BRANCH}/${notebook(s)}`,
  solution: s => `https://github.com/${REPO}/blob/${BRANCH}/solutions/SE0${s.n}_SL_${s.file}.ipynb`,
  slides: s => `${ROOT}slides/SE0${s.n}.pdf`,
  page: s => `${ROOT}sessions/${s.id}.html`,
};
const $ = (q, el = document) => el.querySelector(q), $$ = (q, el = document) => [...el.querySelectorAll(q)];

const press = (group, b) => $$("button", group).forEach(o => o.setAttribute("aria-pressed", o === b));
// A row of buttons that act like radio buttons. fn receives the data-v of the chosen one.
const choose = (id, fn) => { $(id).onclick = e => { const b = e.target.closest("button"); if (b) { press($(id), b); fn(b.dataset.v); } }; };
// A slider with its value shown beside the label (<output id="...-out">)
const slider = (id, show, fn) => { const el = $(id), go = () => { $(id + "-out").textContent = show(+el.value); fn(+el.value); }; el.oninput = go; go(); return el; };
const escapeHtml = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
// A list of steps on the left, an explanation on the right. Each step: [code, name, text, common error]
function stepList(list, what, STEPS) {
  $(list).innerHTML = STEPS.map(([code, name], i) => `<li><button type="button" aria-pressed="${!i}"><b>${i + 1}</b><span>${name}<code>${escapeHtml(code)}</code></span></button></li>`).join("");
  const show = i => { const [, name, text, bug] = STEPS[i]; $(what).innerHTML = `<h3>${name}</h3><p class="lede">${text}</p><p class="bug"><b>Common error.</b> ${bug}</p>`; };
  $(list).onclick = e => { const b = e.target.closest("button"); if (b) { press($(list), b); show($$("button", $(list)).indexOf(b)); } };
  show(0);
}

{
  const here = document.body.dataset.session ? +document.body.dataset.session : null;   // null on pages without a session
  const pages = [["index.html#schedule", "Schedule"], ["setup.html", "Set-up"], ["how-to.html", "How-tos and tips"], ["glossary.html", "Glossary"]]
    .map(([href, name]) => `<a href="${ROOT}${href}">${name}</a>`).join("");
  document.body.insertAdjacentHTML("afterbegin", `<a class="skip" href="#main">Skip to content</a>
    <header class="band"><a class="brand" href="${ROOT}index.html"><span class="long">Deep Learning</span><span class="short">DL</span><span class="word"> Workshop</span></a>
    <nav aria-label="Sessions" style="margin-left:auto"><ol class="pager">${[PRE, ...SESSIONS].map(s =>
      `<li><a href="${LINKS.page(s)}" aria-label="${s.n ? `Session ${s.n}` : "Pre-read"}: ${s.name}" title="${s.name}"${s.n === here ? ' aria-current="page"' : ""}><span>${s.n}</span></a></li>`).join("")}</ol></nav>
    <nav class="links" aria-label="Pages">${pages}</nav><details class="menu"><summary>Menu</summary><div>${pages}</div></details></header>`);
  document.body.insertAdjacentHTML("beforeend", `<footer class="foot"><span>Faculty of Science and Engineering, The University of Manchester</span>
    <a href="https://github.com/${REPO}">GitHub repository</a><a href="https://github.com/${REPO}/issues">Report a problem</a></footer>`);
  if (here !== null) {
    $(".stack").innerHTML = `<a data-link="colab" style="--c:var(--orange)">Open the notebook in Colab<small>${here ? "Code along with us." : "Work at your own pace."} No installation.</small></a>
      ${here ? `<a data-link="slides" style="--c:var(--pink)">Slides<small>PDF, with links to these figures</small></a>` : `<a href="${ROOT}setup.html" style="--c:var(--pink)">Set-up guide<small>Colab in five minutes, step by step</small></a>`}
      <a data-link="solution" style="--c:var(--green)">Solution notebook<small>Every exercise, filled in</small></a>
      <a data-link="github">View on GitHub<small>Read the notebook without running it</small></a>`;
    const near = (s, other) => s ? `<a href="${LINKS.page(s)}" style="--c:var(--${s.color === "ink" ? "violet-2" : s.color})"><small>${s.n ? `Session ${s.n}` : "Pre-read"}</small>${s.name}</a>` : other;
    $(".next").innerHTML = near(here && session(here - 1), `<a href="${ROOT}setup.html" style="--c:var(--paper)"><small>Before you start</small>Set up Colab</a>`)
      + near(SESSIONS[here], `<a href="${ROOT}how-to.html" style="--c:var(--pink)"><small>Your own project</small>How-tos and tips</a>`);
  }
  // A figure with data-page gets a link to that page of the slides
  for (const f of $$("[data-page]")) f.insertAdjacentHTML(f.matches(".steps") ? "afterend" : "beforeend", `<p class="toslide"><a href="${LINKS.slides(session(here))}#page=${f.dataset.page}">See this on slide ${f.dataset.page}</a></p>`);
  for (const a of $$("[data-link]")) a.href = LINKS[a.dataset.link](session(a.dataset.n ? +a.dataset.n : here));
  // Copy buttons, and light syntax colours
  for (const c of $$(".code")) {
    const pre = $("pre", c); if (pre.children.length) continue;
    pre.innerHTML = escapeHtml(pre.textContent).replace(/(#[^\n]*)|("[^"\n]*"|'[^'\n]*')|\b(def|class|return|for|in|if|else|with|import|from|as|assert|not|and|or|lambda|None|True|False)\b/g,
      (m, c, s, k) => `<span class="${c ? "c" : s ? "s" : "k"}">${m}</span>`);
  }
  for (const b of $$(".code button")) b.onclick = () => navigator.clipboard.writeText($("pre", b.parentNode).innerText)
    .then(() => { b.textContent = "Copied"; setTimeout(() => b.textContent = "Copy", 1500); }).catch(() => b.textContent = "Select and copy");
}
