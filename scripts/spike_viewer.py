#!/usr/bin/env python3
"""Build a standalone Spike viewer, e.g. spike_viewer.py build/cvw_b3/spike."""

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from profile_spike import instruction_counts, summarize_instructions, tool_path


ROOT = Path(__file__).resolve().parents[1]
ADDR2LINE = "riscv64-unknown-elf-addr2line"
HISTOGRAM_LINE = re.compile(r"(?:0x)?([0-9a-fA-F]+)\s+([0-9]+)")
INSTRUCTION_LINE = re.compile(r"^\s*([0-9a-fA-F]+):\s*\t([0-9a-fA-F ]+)\t(.+)$")
SOURCE_LINE = re.compile(r"(.+):(\d+)(?:\s+.*)?")


def load_instructions(folder):
    counts = Counter()
    for line in (folder / "spike.histogram").read_text(encoding="utf-8").splitlines():
        match = HISTOGRAM_LINE.fullmatch(line.strip())
        if match:
            counts[int(match[1], 16)] += int(match[2])
    if not counts:
        raise ValueError("spike.histogram has no PC counts")

    # The -S listing mixes C text with instructions. Keep the objdump rows.
    instructions = []
    for line in (folder / "instruction_list.txt").read_text(encoding="utf-8").splitlines():
        match = INSTRUCTION_LINE.match(line)
        if match:
            pc = match[1].lower()
            instructions.append((pc, match[2].strip(), match[3].strip(), counts[int(pc, 16)]))
    if not instructions:
        raise ValueError("instruction_list.txt has no instructions with machine code")
    if not any(row[3] for row in instructions):
        raise ValueError("no instruction addresses match spike.histogram")
    return instructions, sum(counts.values())


def load_sources(elf, instructions):
    tool = tool_path(ADDR2LINE)
    if not Path(tool).is_file():
        raise ValueError(f"{ADDR2LINE} is missing. Run make setup or put it on PATH.")

    # -a marks the start of each PC. -i adds its inline callers to the mapping.
    addresses = {int(row[0], 16): index for index, row in enumerate(instructions)}
    result = subprocess.run(
        [tool, "-a", "-i", "-e", elf], check=True, text=True, capture_output=True,
        input="".join(f"0x{row[0]}\n" for row in instructions),
    )
    files = {}
    elf_mtime = elf.stat().st_mtime
    build = ROOT / "build"
    kernel_names = {path.name for path in (ROOT / "src/kernels").rglob("*.[ch]")}
    for line in result.stdout.splitlines():
        if line.startswith("0x"):
            index = addresses[int(line, 16)]
            continue
        match = SOURCE_LINE.fullmatch(line)
        if not match:
            continue
        source = ROOT / match[1]
        if build in source.parents:
            # Experiments can compile a copy of the kernel under build/.
            name = source.relative_to(ROOT).as_posix()
        else:
            # Absolute paths in DWARF can come from a different checkout.
            _, marker, relative = ("/" + match[1]).rpartition("/src/")
            if not marker:
                continue
            name = "src/" + relative
            source = ROOT / name
        if name not in files:
            if source.suffix not in {".c", ".h"} or not source.is_file():
                continue
            files[name] = {
                "lines": source.read_text(encoding="utf-8").splitlines(),
                "newer": source.stat().st_mtime > elf_mtime,
                "kernel": name.startswith("src/kernels/") or (
                    build in source.parents and source.name in kernel_names
                ),
                "rows": {},
            }
        number = int(match[2])
        if 0 < number <= len(files[name]["lines"]):
            rows = files[name]["rows"].setdefault(number, [])
            if not rows or rows[-1] != index:
                rows.append(index)

    if not files:
        raise ValueError("ELF has no matching C sources. Build it with -g first.")

    # Count each PC once per file, including instructions with several inline frames.
    for source in files.values():
        indexes = {index for rows in source["rows"].values() for index in rows}
        source["retired"] = sum(instructions[index][3] for index in indexes)
        source["mix"] = instruction_counts(instructions[index] for index in sorted(indexes))

    # The ELF can link several implementations of an operator. Show the one
    # used most in this profile, with the build's own version breaking a tie.
    kernels = {}
    for name in sorted(files, key=lambda name: (
        files[name]["retired"], elf.parent in (ROOT / name).parents,
        Path(name).parent.name == elf.parent.name,
    ), reverse=True):
        if files[name]["kernel"]:
            kernels.setdefault(Path(name).name, name)
    for name in list(files):
        if files[name]["kernel"] and kernels[Path(name).name] != name:
            del files[name]

    first = max(files, key=lambda name: (files[name]["kernel"], files[name]["retired"]))
    return dict(sorted(files.items())), first


HTML = """<!doctype html>
<html lang="zh-Hant">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spike Instruction Viewer</title>
<style>
  * { box-sizing: border-box; }
  body { margin: 0; height: 100dvh; display: grid; grid-template-rows: auto auto minmax(0, 1fr);
         background: #f0f2ef; color: #172520; font: 14px system-ui, sans-serif; }
  header { background: #172c27; color: #fff; padding: 14px 22px; display: flex;
           align-items: baseline; flex-wrap: wrap; gap: 8px 18px; }
  h1 { font-size: 18px; margin: 0; }
  #build { color: #bdd2c9; font-family: monospace; }
  #profile { margin: 10px 12px 0; padding: 8px 12px; background: white;
             border: 1px solid #d2dbd5; border-radius: 8px; max-height: 38vh; overflow: auto; }
  #profile summary { cursor: pointer; font-weight: 600; }
  #profile p { margin: 7px 0 0; }
  main { display: grid; grid-template-columns: minmax(0, var(--left, 54fr)) 12px
                                                               minmax(0, var(--right, 46fr));
         padding: 12px; min-height: 0; }
  #divider { display: grid; place-items: center; cursor: col-resize; touch-action: none; }
  #divider::before { content: ''; width: 3px; height: 44px; border-radius: 3px; background: #a8b9ae; }
  #divider:hover::before, #divider:focus-visible::before { background: #287351; }
  section { min-width: 0; min-height: 0; background: #fff; border: 1px solid #d2dbd5;
            border-radius: 8px; overflow: hidden; display: flex; flex-direction: column; }
  .toolbar { min-height: 54px; padding: 10px 12px; display: flex; flex-wrap: wrap;
             align-items: center; gap: 6px 12px; border-bottom: 1px solid #d2dbd5; }
  h2 { font-size: 14px; margin: 0; }
  .retired { color: #235f48; font-variant-numeric: tabular-nums; }
  #status { color: #40594e; }
  select { max-width: 100%; padding: 5px; border: 1px solid #9cac9f; border-radius: 4px;
           background: #fff; color: #172520; font: 12px monospace; }
  #warning { margin: 0; padding: 7px 12px; background: #fff3cf; color: #624403; }
  .scroll { flex: 1; overflow: auto; }
  table { width: 100%; border-spacing: 0; white-space: pre;
          font: 13px/1.7 ui-monospace, Consolas, monospace; }
  th { position: sticky; top: 0; text-align: left; background: #e5eee8; }
  td, th { padding: 1px 10px; }
  td { border-bottom: 1px solid #f0f2ef; }
  th:nth-child(3), td:nth-child(3) { text-align: right; }
  td:nth-child(3) { color: #235f48; }
  td.zero { color: #65706a; }
  tbody tr { cursor: pointer; }
  tbody tr:hover { background: #eff7f2; }
  tbody tr.selected { background: #ffecad; }
  .word { color: inherit; background: none; border: 0; padding: 0; font: inherit; cursor: pointer; }
  .source-line { display: grid; grid-template-columns: 5ch 1fr; align-items: baseline;
                 min-width: 100%; width: max-content; border: 0; text-align: left;
                 padding: 1px 12px 1px 3px; background: #fff; color: #23332a;
                 font: 13px/1.6 ui-monospace, Consolas, monospace; cursor: pointer; }
  .source-line:hover { background: #eff7f2; }
  .source-line:focus-visible { outline: 2px solid #287351; outline-offset: -2px; }
  .source-line.selected { background: #ffecad; box-shadow: inset 3px 0 #9b6908; }
  .number { text-align: right; padding-right: 1.3ch; color: #5e6b61; }
  .source-line code { white-space: pre; tab-size: 4; font: inherit; }
  @media (max-width: 780px) {
    main { grid-template-columns: minmax(0, 1fr); grid-template-rows: 1fr 1fr; gap: 12px; }
    #divider { display: none; }
  }
</style>
<header><h1>Spike Instruction Viewer</h1><span id="build"></span></header>
<details id="profile">
  <summary>Profile Summary</summary>
  <p id="profile-totals"></p>
  <p id="profile-mix"></p>
  <p id="profile-source"></p>
</details>
<main>
  <section aria-labelledby="instruction-title">
    <div class="toolbar">
      <h2 id="instruction-title">指令清單</h2>
      <span id="total-retired" class="retired" title="ELF 內的 Spike histogram 次數總和"></span>
      <span id="status" role="status">點選指令或 C 程式碼查看對應位置</span>
    </div>
    <div class="scroll" id="instructions" tabindex="0" aria-label="指令清單">
      <table>
        <thead><tr><th>PC</th><th>Machine code</th><th>Histogram</th><th>Disassembly</th></tr></thead>
        <tbody id="instruction-rows"></tbody>
      </table>
    </div>
  </section>
  <div id="divider" tabindex="0" role="separator" aria-label="調整左右欄寬度"
       aria-orientation="vertical" aria-controls="instructions source"
       aria-valuemin="20" aria-valuemax="80" aria-valuenow="54"></div>
  <section aria-labelledby="source-title">
    <div class="toolbar">
      <h2 id="source-title"><label for="file">C 原始碼</label></h2><select id="file"></select>
      <span id="source-retired" class="retired" aria-live="polite"></span>
    </div>
    <p id="warning" hidden>原始碼的修改時間比 ELF 新，行號可能已經變動。</p>
    <div class="scroll" id="source"></div>
  </section>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
  const data = JSON.parse(document.querySelector('#data').textContent);
  const file = document.querySelector('#file');
  const source = document.querySelector('#source');
  const status = document.querySelector('#status');
  const instructions = document.querySelector('#instructions');
  const format = new Intl.NumberFormat('en-US');
  let selectedRows = [];
  let selectedLines = [];

  // Reverse the source-to-PC map so a click on either pane uses the same data.
  const locations = data.instructions.map(() => new Map());
  for (const [name, sourceFile] of Object.entries(data.sources)) {
    for (const [number, indexes] of Object.entries(sourceFile.rows)) {
      for (const index of indexes) {
        if (!locations[index].has(name)) locations[index].set(name, []);
        locations[index].get(name).push(Number(number));
      }
    }
  }

  document.querySelector('#build').textContent = data.build;
  document.querySelector('#total-retired').textContent =
    `ELF retired instructions ${format.format(data.summary.retired)}`;
  const summary = data.summary;
  const mixText = (mix, total) => Object.entries(mix).sort((a, b) => b[1] - a[1])
    .map(([name, count]) => `${name} ${format.format(count)} (${(100 * count / total).toFixed(2)}%)`)
    .join(' · ');
  let totals = `ELF retired ${format.format(summary.retired)} · outside ELF ${format.format(data.totalRetired - summary.retired)} · .text ${format.format(summary.textBytes)} bytes · ` +
    `loads ${format.format(summary.loads)} · stores ${format.format(summary.stores)} · ` +
    `custom ${(100 * summary.custom / summary.retired).toFixed(2)}%`;
  if (summary.macs) {
    totals += ` · MAC/instruction ${summary.macsPerInstruction.toFixed(6)}` +
      ` · load/MAC ${summary.loadsPerMac.toFixed(6)} · store/MAC ${summary.storesPerMac.toFixed(6)}`;
  }
  document.querySelector('#profile-totals').textContent = totals;
  document.querySelector('#profile-mix').textContent = mixText(summary.mix, summary.retired);
  const table = document.querySelector('#instruction-rows');
  const rows = data.instructions.map(([pc, word, asm, count], index) => {
    const row = table.insertRow();
    row.insertCell().textContent = pc;
    const code = document.createElement('button');
    code.type = 'button';
    code.className = 'word';
    code.textContent = word;
    code.setAttribute('aria-label', `${pc} machine code ${word}`);
    row.insertCell().append(code);
    const histogram = row.insertCell();
    histogram.textContent = format.format(count);
    histogram.classList.toggle('zero', count === 0);
    row.insertCell().textContent = asm.replace(/\\t/g, ' ');
    row.addEventListener('click', () => selectInstruction(index));
    return row;
  });

  function clearSelection() {
    for (const row of selectedRows) row.classList.remove('selected');
    for (const line of selectedLines) {
      line.classList.remove('selected');
      line.setAttribute('aria-pressed', 'false');
    }
    selectedRows = [];
    selectedLines = [];
  }

  function highlight(instructionRows, sourceLines) {
    selectedRows = instructionRows;
    selectedLines = sourceLines;
    for (const row of selectedRows) row.classList.add('selected');
    for (const line of selectedLines) {
      line.classList.add('selected');
      line.setAttribute('aria-pressed', 'true');
    }
  }

  function centerInPane(item, container) {
    if (!item) return;
    const target = item.getBoundingClientRect();
    const pane = container.getBoundingClientRect();
    container.scrollTop += target.top - pane.top - (pane.height - target.height) / 2;
  }

  function selectLine(button, number, matches) {
    clearSelection();
    highlight(matches.map(index => rows[index]), [button]);
    status.textContent = `第 ${number} 行 · ${matches.length} 筆對應指令`;
    centerInPane(selectedRows[0], instructions);
  }

  function selectInstruction(index) {
    clearSelection();
    const pc = data.instructions[index][0];
    const candidates = locations[index];
    const names = [...candidates.keys()];
    const name = candidates.has(file.value) ? file.value :
      names.find(name => data.sources[name].kernel) || names[0];
    if (!name) {
      highlight([rows[index]], []);
      status.textContent = `PC ${pc} · 目前的 C 檔沒有對應行號`;
      return;
    }
    if (name !== file.value) {
      file.value = name;
      showSource();
    }
    const numbers = candidates.get(name);
    highlight([rows[index]], numbers.map(number => source.children[number - 1]));
    status.textContent = `PC ${pc} · 第 ${numbers.join('、')} 行`;
    centerInPane(selectedLines[0], source);
  }

  function showSource() {
    clearSelection();
    status.textContent = '點選指令或 C 程式碼查看對應位置';
    const { lines, rows: matches, newer, retired, mix } = data.sources[file.value];
    const share = (100 * retired / summary.retired).toFixed(2);
    document.querySelector('#source-retired').textContent =
      `Retired instructions ${format.format(retired)} (${share}%)`;
    document.querySelector('#warning').hidden = !newer;
    document.querySelector('#profile-source').textContent =
      `${file.value} · ${retired ? mixText(mix, retired) : '0 retired'}`;
    const fragment = document.createDocumentFragment();
    lines.forEach((line, index) => {
      const number = index + 1;
      const button = document.createElement('button');
      button.className = 'source-line';
      button.type = 'button';
      button.setAttribute('aria-pressed', 'false');
      const label = document.createElement('span');
      label.className = 'number';
      label.textContent = number;
      const code = document.createElement('code');
      code.textContent = line;
      button.append(label, code);
      button.addEventListener('click', () => selectLine(button, number, matches[number] || []));
      fragment.append(button);
    });
    source.replaceChildren(fragment);
    source.scrollTop = 0;
    source.scrollLeft = 0;
  }

  for (const name of Object.keys(data.sources)) file.add(new Option(name, name));
  file.value = data.first;
  file.addEventListener('change', showSource);
  showSource();

  const layout = document.querySelector('main');
  const divider = document.querySelector('#divider');

  function resizePanes(percent) {
    const left = Math.max(20, Math.min(80, Math.round(percent)));
    layout.style.setProperty('--left', `${left}fr`);
    layout.style.setProperty('--right', `${100 - left}fr`);
    divider.setAttribute('aria-valuenow', left);
  }

  divider.addEventListener('pointerdown', event => {
    if (event.button === 0) divider.setPointerCapture(event.pointerId);
  });
  divider.addEventListener('pointermove', event => {
    if (!divider.hasPointerCapture(event.pointerId)) return;
    const left = layout.firstElementChild.getBoundingClientRect().left;
    const right = layout.lastElementChild.getBoundingClientRect().right;
    const handle = divider.offsetWidth;
    resizePanes(100 * (event.clientX - left - handle / 2) / (right - left - handle));
  });
  divider.addEventListener('keydown', event => {
    const left = Number(divider.getAttribute('aria-valuenow'));
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      resizePanes(left + (event.key === 'ArrowLeft' ? -5 : 5));
      event.preventDefault();
    }
  });
</script>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="Generate a local HTML viewer for a Spike build.")
    parser.add_argument("build", type=Path, help="build name (cvw_b3) or directory (build/cvw_b3/spike)")
    parser.add_argument("--estimated-macs", type=Path, help="optional model MAC counts")
    parser.add_argument("--output", type=Path, help="HTML output path")
    args = parser.parse_args()
    folder = args.build
    if not folder.is_dir() and len(folder.parts) == 1:
        folder = ROOT / "build" / folder
    folder = folder.resolve()
    if (folder / "spike/spike.histogram").is_file():
        folder = folder / "spike"
    estimated_macs = args.estimated_macs
    if estimated_macs is None and folder.name == "spike":
        candidate = folder.parent.parent / "common/estimated_macs.txt"
        if candidate.is_file():
            estimated_macs = candidate

    try:
        instructions, total_retired = load_instructions(folder)
        elf = folder / "efficientnet_spike.elf"
        sources, first = load_sources(elf, instructions)
        data = {
            "build": folder.parent.name if folder.name == "spike" else folder.name,
            "instructions": instructions, "sources": sources,
            "first": first, "totalRetired": total_retired,
            "summary": summarize_instructions(instructions, elf, estimated_macs),
        }
        # Escape '<' so source text cannot close the JSON script element.
        encoded = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
        output_dir = folder
        make_build = ROOT / "build"
        if folder.is_relative_to(make_build):
            output_dir = ROOT / "build_manual" / folder.relative_to(make_build)
        output = args.output or output_dir / "spike_viewer.html"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(HTML.replace("__DATA__", encoded, 1), encoding="utf-8")
    except subprocess.CalledProcessError as error:
        parser.error(error.stderr.strip() or str(error))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(output)


if __name__ == "__main__":
    main()
