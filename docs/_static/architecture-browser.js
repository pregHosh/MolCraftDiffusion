(() => {
  const page = document.querySelector("#model-architectures");
  const sections = Array.from(page.querySelectorAll(":scope > section"));
  if (!sections.length) return;

  const controls = document.createElement("div");
  controls.className = "arch-controls";
  controls.innerHTML = '<label>Category<select></select></label><label>Search all models<input type="search" placeholder="Model, config, or capability"></label><span role="status"></span>';
  page.querySelector("h1").after(controls);
  const select = controls.querySelector("select");
  const search = controls.querySelector("input");
  const status = controls.querySelector('[role="status"]');
  const intros = Array.from(page.querySelectorAll(":scope > p"));
  const guide = document.createElement("details");
  guide.innerHTML = "<summary>Training configs and pretrained checkpoints</summary>";
  controls.after(guide);
  intros.forEach(p => guide.append(p));
  const zooTip = page.querySelector(":scope > .admonition");
  if (zooTip) guide.append(zooTip);

  const entries = new Map();
  for (const section of sections) {
    const heading = section.querySelector("h2").firstChild.textContent.trim();
    select.add(new Option(heading, section.id));
    const tables = section.querySelectorAll("table");
    const items = [];
    for (const table of tables) {
      const list = document.createElement("div");
      list.className = "arch-models";
      const headers = Array.from(table.tHead.rows[0].cells, cell => cell.textContent.trim());
      for (const row of table.tBodies[0].rows) {
        const cells = Array.from(row.cells);
        const model = headers.indexOf("Model");
        const name = cells[model >= 0 ? model : 0].textContent.trim();
        const item = document.createElement("details");
        const summary = document.createElement("summary");
        summary.textContent = model >= 0 ? name.split(" (")[0] : name.replaceAll(".yaml", "");
        const condition = headers.indexOf("Conditioned on");
        if (condition >= 0) summary.textContent += " · " + cells[condition].textContent.trim();
        item.append(summary);
        const details = document.createElement("dl");
        cells.forEach((cell, index) => {
          const label = document.createElement("dt");
          label.textContent = headers[index];
          const value = document.createElement("dd");
          value.append(...cell.childNodes);
          details.append(label, value);
        });
        item.append(details);
        list.append(item);
        items.push(item);
      }
      table.replaceWith(list);
    }
    if (items.length) entries.set(section, items);
  }

  function render() {
    const query = search.value.trim().toLowerCase();
    let matches = 0;
    for (const section of sections) {
      const items = entries.get(section) || [];
      let visible = 0;
      for (const item of items) {
        item.hidden = Boolean(query && !item.textContent.toLowerCase().includes(query));
        if (!item.hidden) visible++;
      }
      section.hidden = query ? !visible : section.id !== select.value;
      if (!section.hidden) matches += visible;
    }
    status.textContent = query ? matches + (matches === 1 ? " matching entry" : " matching entries") : "";
  }

  function followLink() {
    const target = document.getElementById(location.hash.slice(1));
    const section = sections.find(s => s.contains(target)) || sections[0];
    select.value = section.id;
    search.value = "";
    render();
    if (target && section.contains(target)) target.scrollIntoView();
  }
  select.addEventListener("change", () => {
    search.value = "";
    history.pushState(null, "", "#" + select.value);
    render();
  });
  search.addEventListener("input", render);
  window.addEventListener("hashchange", followLink);
  followLink();
})();
