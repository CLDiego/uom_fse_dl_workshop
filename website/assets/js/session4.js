// Session 4: what may be shared, checkable requests, the bug hunt, broadcasting and the checklist.
{
  /* 1. May I paste this? */
  const PASTE = [
    ["An API key or password", "red", "Never, in any tool", "Keys and tokens hide in notebooks and configuration files. Search for them before you paste. If one has slipped out, replace it at once."],
    ["Patient data or interviews", "orange", "Stop and ask first", "Ask the Information Governance Office. The same goes for data under an ethics approval, a non-disclosure agreement or export control."],
    ["Unpublished results", "violet-2", "Approved tools only", "The University classes this as Restricted. If you should not store it in SharePoint or send it by email, do not upload it."],
    ["Code for a company project", "orange", "Stop and ask first", "Your contract decides, not the tool. Ask before you share any of it."],
    ["A public dataset", "green", "Any tool", "Public data, invented examples and general questions are fine."],
    ["An error message", "green", "Any tool, after a look", "Read it first. A message can contain file paths, user names or a line of your data."],
  ];
  const showPaste = i => { const [, c, head, text] = PASTE[i]; $("#may").style.setProperty("--c", `var(--${c === "red" ? "orange" : c === "orange" ? "pink" : c})`); $("#may").innerHTML = `<b>${head}</b>${text}`; };
  $("#what-paste").innerHTML = PASTE.map(([name], i) => `<button type="button" class="btn" style="font-family:var(--sans);font-weight:600" data-v="${i}" aria-pressed="${!i}">${name}</button>`).join("");
  choose("#what-paste", v => showPaste(+v)); showPaste(0);

  /* 2. Requests */
  const ASK = [
    ["write a pytorch dataset for my dataframe", `Write a PyTorch Dataset class AirfoilDataset(df) for a pandas DataFrame df. The first five columns are float inputs and the column "spl_db" is the target.
len(ds) is the number of rows. ds[i] returns (x, y): x is a float32 tensor of shape (5,) with the inputs of row i, and y is a float32 tensor of shape (1,) with the target of row i.
Use only torch and pandas.`],
    ["why doesn't it work", `I am using PyTorch 2 in a notebook. This cell raises
<paste the full error message>
Here is the code:
<paste the smallest part that still fails>
What is the cause, and what is the smallest fix?`],
    ["make it better", `Review this training loop for data leakage, train and eval mode, gradient handling and shape errors.
List each problem with its line and a fix. Do not rewrite other code.
<paste the loop>`],
    ["write some tests", `Write pytest-style tests for this function, including edge cases.
At least one test must use an input for which the answer is known by hand, and must fail if the function returns a constant.
<paste the function>`],
  ];
  const showAsk = i => { $("#vague").textContent = `“${ASK[i][0]}”`; $("#good").textContent = ASK[i][1]; };
  choose("#task", v => showAsk(+v)); showAsk(0);

  /* 3. Bug hunt. Each bug: [lines that count, title, explanation, repaired code] */
  const PARTS = [
    {code: `def prepare_data(df, seed=0):
    """Split the data, scale the inputs and standardise the target."""
    X, y = df.iloc[:, :5].values, df["spl_db"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
    scaler = StandardScaler().fit(X)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    mean, std = y_train.mean(), y_train.std()
    y_train, y_test = (y_train - mean) / std, (y_test - mean) / std
    tensors = [torch.tensor(a, dtype=torch.float32) for a in (X_train, y_train, X_test, y_test)]
    return *tensors, scaler`, bugs: [
      [[4], "The scaler saw the test data", "It is fitted on X, which includes the test rows. Their mean and spread leak into the training.", "scaler = StandardScaler().fit(X_train)"],
      [[2], "The target has the wrong shape", "Single brackets give (N,), but the network returns (N, 1). The loss then compares every prediction with every target.", 'X, y = df.iloc[:, :5].values, df[["spl_db"]].values']]},
    {code: `def train(model, X, y, epochs=300, lr=1e-2):
    """Train on the full batch with AdamW."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    model.train()
    for epoch in range(epochs):
        # forward pass, update, gradients
        loss = loss_fn(model(X), y)
        optimizer.step()
        loss.backward()
    return model`, bugs: [
      [[5, 7], "The gradients are never reset", "There is no zero_grad() at the start of the loop. PyTorch adds new gradients to the old ones, and the updates become erratic.", "optimizer.zero_grad()   # first line inside the loop"],
      [[8, 9, 6], "The update comes before the gradients", "step() changes weights that backward() still needs, so the second step crashes. If you add zero_grad() and leave this, the crash disappears and the network never learns.", "loss.backward()\noptimizer.step()"]]},
    {code: `def predict(model, X):
    # no gradients needed here
    with torch.inference_mode():
        return model(X)

def run_experiment(df, epochs=300):
    """Choose the learning rate, train the final model and report the test R²."""
    X_train, y_train, X_test, y_test, scaler = prepare_data(df)
    X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=0)
    lr = pick_lr(X_train, y_train, X_test, y_test)
    torch.manual_seed(0)
    model = train(make_model(), X_train, y_train, epochs=epochs, lr=lr)
    errors = predict(model, X_test) - y_test
    r2 = 1 - (errors ** 2).sum() / ((y_test - y_test.mean()) ** 2).sum()
    return lr, r2.item()`, bugs: [
      [[0, 1, 2, 3], "The model is still in training mode", "There is no model.eval(), so dropout stays active. The predictions are noisy and differ at every call.", "model.eval()   # before inference_mode"],
      [[9], "The learning rate was chosen on the test set", "The test score is then no longer an independent result. The validation split was made one line earlier and never used.", "lr = pick_lr(X_fit, y_fit, X_val, y_val)"]]},
  ];
  let part = 0; const found = PARTS.map(() => new Set()), missed = PARTS.map(() => new Set());
  function showScript() {
    const {code, bugs} = PARTS[part];
    $("#script").innerHTML = code.split("\n").map((l, i) => { const hit = bugs.some((b, k) => found[part].has(k) && b[0].includes(i));
      return l ? `<button type="button" data-i="${i}" class="${hit ? "found" : missed[part].has(i) ? "miss" : ""}">${escapeHtml(l)}</button>` : "<br>"; }).join("");
    const n = found[part].size, last = missed[part].size && n < 2;
    $("#notes").innerHTML = `<p class="sec">${n} of 2 bugs found in this part. ${last ? "The dark red lines are correct." : ""}</p>` + bugs.map((b, k) => found[part].has(k)
      ? `<div class="verdict" style="--c:var(--green);margin:0"><b>${b[1]}</b>${b[2]}<pre style="font:14px/1.6 var(--mono);overflow-x:auto;margin-top:10px">${escapeHtml(b[3])}</pre></div>` : "").join("");
  }
  $("#script").onclick = e => { const b = e.target.closest("button"); if (!b) return; const i = +b.dataset.i, k = PARTS[part].bugs.findIndex(x => x[0].includes(i));
    k < 0 ? missed[part].add(i) : found[part].add(k); showScript(); $(`[data-i="${i}"]`, $("#script")).focus({preventScroll: true}); };
  $("#reveal").onclick = () => { found[part] = new Set([0, 1]); showScript(); };
  choose("#part", v => { part = +v; showScript(); }); showScript();

  /* 4. Broadcasting */
  let right = false;
  const drawPairs = plotless($("#pairs"), 330, w => {
    const c = Math.min(64, (w - 90) / 5), x0 = 80, y0 = 50; let s = `<text x="0" y="${y0 - 28}">prediction</text><text x="${x0}" y="${y0 - 28}">target</text>`;
    const box = (x, y, t, fill, ink = "var(--ink)") => `<rect x="${x}" y="${y}" width="${c - 4}" height="${c - 4}" fill="${fill}"/><text x="${x + c / 2 - 2}" y="${y + c / 2 + 4}" text-anchor="middle" style="font-size:16px;font-weight:600;fill:${ink}">${t}</text>`;
    for (let i = 0; i < 4; i++) { s += box(8, y0 + i * c, i + 1, "var(--blue)");
      if (right) s += box(x0, y0 + i * c, i + 1, "var(--violet-2)") + `<text x="${x0 + c + 8}" y="${y0 + i * c + c / 2 + 3}">error 0</text>`;
      else for (let j = 0; j < 4; j++) { const e = (i - j) ** 2; s += box(x0 + j * c, y0 + i * c, e, e ? `rgba(226,73,44,${.25 + e / 13})` : "var(--shade)"); if (!i) s += `<text class="lab" x="${x0 + j * c + c / 2 - 2}" y="${y0 - 8}" text-anchor="middle">${j + 1}</text>`; } }
    return s;
  });
  const showPairs = () => { $("#nerr").textContent = right ? 4 : 16; $("#mse").textContent = right ? "0" : "2.5"; drawPairs(); };
  choose("#target", v => { right = v === "1"; showPairs(); }); showPairs();

  /* 5. What each bug does to the score */
  $("#effects").innerHTML = [["Correct code", .94, "0.94"], ["Scaler saw the test data", .94, "0.94"], ["Chosen on the test set", .94, "0.94"], ["No eval()", .93, "0.93"], ["No zero_grad()", 0, "about 0"], ["step() before backward()", 0, "about 0"], ["Wrong target shape", 0, "about −300"]]
    .map(([n, v, t], i) => `<div><span>${n}</span><i style="width:${v * 100}%;background:var(--${i ? "red" : "violet"})"></i><b>${t}</b></div>`).join("");

  /* 6. Checklist, remembered in this browser */
  const LIST = [["Run it on a tiny input", "Use one for which you know the answer: shapes, types, a value worked out by hand."], ["Check the split", "Split first. Fit scalers and choose settings without the test set."], ["Check the loop", "zero_grad, forward, loss, backward, step. Then eval() and inference_mode() to predict."],
    ["Check the shapes", "assert pred.shape == y.shape before every loss."], ["Break the code on purpose", "A test must fail when the code is wrong."], ["Check names and packages", "Is the function in the official documentation? Is the package on PyPI, and is it the one you want?"], ["Make it reproducible", "Commit the code, the tests and the package versions. Keep the prompts."], ["Respect the data rules", "Restricted information only in approved tools. Passwords and keys in none."]];
  let ticks = []; try { ticks = JSON.parse(localStorage.getItem("trust-checklist")) || []; } catch {}
  $("#trust").innerHTML = LIST.map(([a, b], i) => `<li><label for="t${i}"><input type="checkbox" id="t${i}"${ticks[i] ? " checked" : ""}><span><b>${a}</b>${b}</span></label></li>`).join("");
  const count = () => { ticks = $$("#trust input").map(e => e.checked); const n = ticks.filter(Boolean).length; $("#done").textContent = n === 8 ? "All eight done. If you can also explain every line, use it." : `${n} of 8 done`; try { localStorage.setItem("trust-checklist", JSON.stringify(ticks)); } catch {} };
  $("#trust").onchange = count; count();
}
