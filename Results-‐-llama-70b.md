<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LLaMA Model Load — OOM Analysis</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --bg: #0f1117;
    --bg2: #161b22;
    --bg3: #1c2128;
    --border: #30363d;
    --text: #e6edf3;
    --text2: #8b949e;
    --text3: #6e7681;
    --accent: #58a6ff;
    --accent-dim: #1f3556;
    --green: #3fb950;
    --green-dim: #0d2a14;
    --red: #f85149;
    --red-dim: #3d1313;
    --amber: #d29922;
    --amber-dim: #2f2208;
    --purple: #bc8cff;
    --purple-dim: #2a1f4a;
    --mono: 'JetBrains Mono', 'Fira Code', 'Cascadia Code', ui-monospace, monospace;
    --sans: -apple-system, 'Segoe UI', system-ui, sans-serif;
  }

  html { background: var(--bg); color: var(--text); font-family: var(--sans); font-size: 15px; line-height: 1.6; }
  body { max-width: 860px; margin: 0 auto; padding: 48px 24px 80px; }

  /* Header */
  .doc-header { border-bottom: 1px solid var(--border); padding-bottom: 28px; margin-bottom: 40px; }
  .doc-header h1 { font-size: 24px; font-weight: 600; color: var(--text); letter-spacing: -0.3px; }
  .doc-meta { display: flex; gap: 20px; margin-top: 10px; flex-wrap: wrap; }
  .pill { font-size: 12px; font-family: var(--mono); background: var(--bg3); border: 1px solid var(--border); color: var(--text2); padding: 3px 10px; border-radius: 20px; }
  .pill.red { background: var(--red-dim); border-color: var(--red); color: var(--red); }

  /* Sections */
  .phase { margin-bottom: 40px; }
  .phase-header { display: flex; align-items: center; gap: 12px; margin-bottom: 16px; }
  .phase-num { font-family: var(--mono); font-size: 11px; color: var(--text3); min-width: 28px; }
  .phase-title { font-size: 14px; font-weight: 600; color: var(--text); text-transform: uppercase; letter-spacing: 0.6px; }
  .phase-badge { font-size: 11px; font-family: var(--mono); padding: 2px 8px; border-radius: 4px; font-weight: 500; }
  .badge-probe { background: var(--purple-dim); color: var(--purple); border: 1px solid var(--purple); }
  .badge-load  { background: var(--amber-dim);  color: var(--amber);  border: 1px solid var(--amber); }
  .badge-oom   { background: var(--red-dim);    color: var(--red);    border: 1px solid var(--red); }

  hr.divider { border: none; border-top: 1px solid var(--border); margin: 40px 0; }

  /* Code blocks */
  pre {
    background: var(--bg2);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 14px 16px;
    font-family: var(--mono);
    font-size: 12.5px;
    line-height: 1.65;
    overflow-x: auto;
    color: var(--text2);
    margin: 12px 0;
  }
  pre .k  { color: var(--accent); }
  pre .v  { color: var(--green); }
  pre .c  { color: var(--text3); font-style: italic; }
  pre .w  { color: var(--amber); }
  pre .e  { color: var(--red); }
  pre .h  { color: var(--purple); }
  code { font-family: var(--mono); font-size: 12.5px; background: var(--bg3); color: var(--accent); padding: 1px 6px; border-radius: 4px; border: 1px solid var(--border); }

  /* Callout notes */
  .note {
    background: var(--bg2);
    border-left: 3px solid var(--accent);
    border-radius: 0 6px 6px 0;
    padding: 12px 16px;
    font-size: 13.5px;
    color: var(--text2);
    margin: 14px 0;
    line-height: 1.6;
  }
  .note.warn { border-color: var(--amber); }
  .note.danger { border-color: var(--red); }

  /* Memory breakdown table */
  .mem-table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 12.5px; margin: 14px 0; }
  .mem-table th { text-align: left; color: var(--text3); font-weight: 500; padding: 6px 12px; border-bottom: 1px solid var(--border); font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; }
  .mem-table td { padding: 7px 12px; color: var(--text2); border-bottom: 1px solid var(--bg3); }
  .mem-table tr:last-child td { border-bottom: none; }
  .mem-table td.label { color: var(--text); font-weight: 500; }
  .mem-table td.num { text-align: right; color: var(--green); }
  .mem-table td.fixed { text-align: right; color: var(--accent); }
  .mem-table td.kv { text-align: right; color: var(--amber); }
  .mem-table td.compute { text-align: right; color: var(--purple); }
  .mem-table td.total { text-align: right; color: var(--red); font-weight: 600; }
  .mem-table th.right { text-align: right; }

  /* Fit result */
  .fit-result { display: flex; align-items: center; gap: 10px; padding: 12px 16px; border-radius: 6px; margin: 16px 0; font-size: 13px; }
  .fit-result.fail { background: var(--red-dim); border: 1px solid var(--red); color: var(--red); }
  .fit-result.pass { background: var(--green-dim); border: 1px solid var(--green); color: var(--green); }
  .fit-result .icon { font-size: 16px; flex-shrink: 0; }
  .fit-result strong { font-family: var(--mono); font-weight: 600; }

  /* RSS progress table */
  .rss-table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 12.5px; margin: 14px 0; }
  .rss-table th { color: var(--text3); font-size: 11px; text-transform: uppercase; letter-spacing: 0.5px; padding: 6px 10px; border-bottom: 1px solid var(--border); font-weight: 500; }
  .rss-table th:not(:first-child) { text-align: right; }
  .rss-table td { padding: 5px 10px; border-bottom: 1px solid var(--bg3); color: var(--text2); }
  .rss-table td:not(:first-child) { text-align: right; }
  .rss-table tr:last-child td { color: var(--red); font-weight: 600; border-bottom: none; }
  .bar-cell { width: 140px; }
  .bar-bg { background: var(--bg3); border-radius: 2px; height: 6px; overflow: hidden; }
  .bar-fill { height: 6px; border-radius: 2px; background: var(--accent); transition: width 0.2s; }
  .rss-table tr:last-child .bar-fill { background: var(--red); }

  /* Final summary */
  .summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; margin: 16px 0; }
  .summary-card { background: var(--bg2); border: 1px solid var(--border); border-radius: 6px; padding: 14px 16px; }
  .summary-card .s-label { font-size: 11px; color: var(--text3); text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 6px; font-family: var(--mono); }
  .summary-card .s-val { font-size: 20px; font-weight: 600; color: var(--text); font-family: var(--mono); }
  .summary-card .s-desc { font-size: 12px; color: var(--text2); margin-top: 3px; }
  .summary-card.highlight { border-color: var(--red); }
  .summary-card.highlight .s-val { color: var(--red); }

  /* Inline list */
  ul.notes-list { list-style: none; padding: 0; margin: 12px 0; }
  ul.notes-list li { font-size: 13.5px; color: var(--text2); padding: 4px 0 4px 18px; position: relative; }
  ul.notes-list li::before { content: '▸'; position: absolute; left: 0; color: var(--text3); font-size: 10px; top: 6px; }

  p { margin: 10px 0; font-size: 14px; color: var(--text2); line-height: 1.7; }
  p strong { color: var(--text); font-weight: 600; }
</style>
</head>
<body>

<div class="doc-header">
  <h1>LLaMA 70B — Load &amp; OOM Analysis</h1>
  <div class="doc-meta">
    <span class="pill">70.55B params</span>
    <span class="pill">80 layers · n_embd 8192</span>
    <span class="pill">IQ1_S / IQ1_M quantization</span>
    <span class="pill">16 GB container limit</span>
    <span class="pill red">OOM @ layer 42</span>
  </div>
</div>

<!-- Phase 1–6: startup -->
<div class="phase">
  <div class="phase-header">
    <span class="phase-num">01–06</span>
    <span class="phase-title">Startup</span>
  </div>
  <pre><span class="k">llama_model_loader:</span> <span class="v">loaded meta data with 36 key-value pairs and 724 tensors</span>

<span class="c">— kv   0: general.architecture = llama</span>
<span class="c">— kv   1: general.type = model</span>
<span class="c">— ...</span>
<span class="c">— kv  35: quantize.imatrix.chunks_count = 689</span>
<span class="c">— type iq1_s: 238 tensors</span>

<span class="k">init_tokenizer:</span> initializing tokenizer for type 2
  load: 0 unused tokens
  load: control token: 128254 / 128249 ...

<span class="k">print_info:</span> arch = llama  ·  n_layer = 80  ·  n_embd = 8192
<span class="k">print_info:</span> model params = <span class="v">70.55 B</span>

<span class="k">load_tensors:</span> layer   0 assigned to CPU ...
<span class="k">load_tensors:</span> layer  80 assigned to CPU

<span class="k">create_tensor:</span> token_embd.weight → output_norm.weight → ... → blk.79.ffn_up.weight</pre>
</div>

<hr class="divider">

<!-- Phase 7–8: Probe 1 -->
<div class="phase">
  <div class="phase-header">
    <span class="phase-num">07–08</span>
    <span class="phase-title">Memory probe 1 — full context</span>
    <span class="phase-badge badge-probe">no_alloc=1</span>
  </div>

  <pre><span class="k">llama_context:</span> n_ctx = <span class="w">131072</span>  ·  n_batch = 2048

<span class="k">llama_kv_cache:</span> size = <span class="w">40960.00 MiB</span>  (131072 cells, 80 layers)
  K (f16): 20480.00 MiB   V (f16): 20480.00 MiB

<span class="k">CPU compute buffer:</span> 466.50 MiB
[MEMCHECK @ pre-scratch-alloc]  RSS=69.2 MB   Virt=157.2 MB
[MEMCHECK @ post-scratch-alloc] RSS=77.4 MB   Virt=279.7 MB</pre>

  <div class="note">
    <code>no_alloc=1</code> probe — the 40960 MiB KV cache is the <em>reported</em> size, not actual RAM. One giant <code>malloc</code> hands out virtual address space; no physical pages are committed until tensor bytes are written. That's why RSS barely moves here.
  </div>

  <table class="mem-table">
    <thead><tr>
      <th>Buffer</th>
      <th class="right">Weights</th>
      <th class="right">KV cache</th>
      <th class="right">Compute</th>
      <th class="right">Total needed</th>
    </tr></thead>
    <tbody>
      <tr>
        <td class="label">Host</td>
        <td class="fixed">13,983 MiB</td>
        <td class="kv">40,960 MiB</td>
        <td class="compute">466 MiB</td>
        <td class="total">55,409 MiB</td>
      </tr>
      <tr>
        <td class="label">CPU_REPACK</td>
        <td class="fixed">1,128 MiB</td>
        <td class="kv">0</td>
        <td class="compute">0</td>
        <td class="total">1,128 MiB</td>
      </tr>
    </tbody>
  </table>

  <div class="fit-result fail">
    <span class="icon">✕</span>
    <span>Fit check failed — available: <strong>7,937 MiB</strong> · needed: <strong>55,409 MiB</strong> · shortfall: <strong>48,496 MiB</strong></span>
  </div>

  <p>
    The only reducible component is the KV cache (40,960 MiB). Weights (13,983 MiB) and compute buffers (466 MiB) are fixed. 
    Reducing context to 4096 drops the KV cache from 40,960 → 1,280 MiB — but the weights stay at 13,983 MiB and the total 
    is still 15,545 MiB, which still exceeds the 7,937 MiB available.
  </p>
</div>

<hr class="divider">

<!-- Phase 9: Probe 2 -->
<div class="phase">
  <div class="phase-header">
    <span class="phase-num">09</span>
    <span class="phase-title">Memory probe 2 — reduced context (4096)</span>
    <span class="phase-badge badge-probe">no_alloc=1</span>
  </div>

  <p>GGUF header → metadata → tokenizer → model hparams → layer device assignment → tensor metadata → <code>done_getting_tensors</code> → buffer sizes reported as 0 → <code>llama_context</code> constructed → KV cache created → backend enumeration.</p>

  <pre><span class="k">llama_kv_cache:</span> size = <span class="v">1280.00 MiB</span>  (4096 cells, 80 layers)
<span class="k">CPU compute buffer:</span> 282.50 MiB
[MEMCHECK @ pre-scratch-alloc]  RSS=76.4 MB   Virt=164.1 MB
[MEMCHECK @ post-scratch-alloc] RSS=78.5 MB   Virt=275.7 MB</pre>

  <table class="mem-table">
    <thead><tr>
      <th>Buffer</th>
      <th class="right">Weights</th>
      <th class="right">KV cache</th>
      <th class="right">Compute</th>
      <th class="right">Total needed</th>
    </tr></thead>
    <tbody>
      <tr>
        <td class="label">Host</td>
        <td class="fixed">13,983 MiB</td>
        <td class="kv">1,280 MiB</td>
        <td class="compute">282 MiB</td>
        <td class="total">15,545 MiB</td>
      </tr>
      <tr>
        <td class="label">CPU_REPACK</td>
        <td class="fixed">1,128 MiB</td>
        <td class="kv">0</td>
        <td class="compute">0</td>
        <td class="total">1,128 MiB</td>
      </tr>
    </tbody>
  </table>

  <div class="fit-result fail">
    <span class="icon">✕</span>
    <span>Fit check failed again — available: <strong>7,937 MiB</strong> · needed: <strong>15,545 MiB</strong> · shortfall: <strong>7,608 MiB</strong></span>
  </div>

  <pre><span class="e">failed to fit params to free device memory: was unable to fit model into system memory by reducing context, abort</span></pre>

  <div class="note warn">
    Despite the message, the program does <strong>not</strong> abort. It stops trying to fit and proceeds with the load anyway.
  </div>
</div>

<hr class="divider">

<!-- Phase 10: Actual load -->
<div class="phase">
  <div class="phase-header">
    <span class="phase-num">10</span>
    <span class="phase-title">Actual load</span>
    <span class="phase-badge badge-load">no_alloc=0</span>
  </div>

  <pre><span class="k">print_info:</span> no_alloc = <span class="v">0</span>
<span class="k">load_tensors:</span> loading model tensors (mmap = false, direct_io = false)</pre>

  <p><strong>Buffer allocation</strong></p>
  <ul class="notes-list">
    <li><strong>CPU buffer</strong> — tensors stored exactly as they are in the file; used as-is during compute.</li>
    <li><strong>CPU_REPACK buffer</strong> — same data rearranged for faster SIMD/vector processing. Only 2 of 724 tensors land here — CPU_REPACK doesn't support IQ1_S, IQ1_M, IQ2_XXS, and the other aggressive quantization types Unsloth used.</li>
  </ul>

  <pre>[MEMCHECK @ pre-buffer-alloc]   RSS=76.8 MB    Virt=164.1 MB
[MEMCHECK @ post-buffer-alloc]  RSS=78.8 MB    Virt=<span class="w">14147.3 MB</span>

[MEMCHECK @ pre-buffer-alloc]   RSS=78.8 MB    Virt=14147.3 MB
[MEMCHECK @ post-buffer-alloc]  RSS=80.8 MB    Virt=<span class="w">15276.1 MB</span>

<span class="k">CPU model buffer size:    </span><span class="v">13983.20 MiB</span>
<span class="k">CPU_REPACK buffer size:   </span><span class="v"> 1128.88 MiB</span></pre>

  <div class="note">
    Total committed to virtual: <strong>~15.1 GB</strong>. RSS still only ~80 MB — the OS has reserved address space but not yet touched the pages.
  </div>
</div>

<hr class="divider">

<!-- Phase 11: Disk reads -->
<div class="phase">
  <div class="phase-header">
    <span class="phase-num">11</span>
    <span class="phase-title">Tensor reads — RSS climb</span>
  </div>

  <pre>[MEMCHECK @ pre-load-all-data] RSS=80.8 MB   Virt=15276.1 MB
<span class="c">load_tensors: reads from disk and memcpy's into buf</span></pre>

  <table class="rss-table">
    <thead><tr>
      <th>Read</th>
      <th>Layer est.</th>
      <th>RSS</th>
      <th class="bar-cell"></th>
    </tr></thead>
    <tbody>
      <tr><td>606 MB</td><td>~0–1</td><td>588.8 MB</td><td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:8%"></div></div></td></tr>
      <tr><td>1,062 MB</td><td>~2</td><td>1,096.8 MB</td><td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:15%"></div></div></td></tr>
      <tr><td>1,545 MB</td><td>~5</td><td>1,580.8 MB</td><td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:21%"></div></div></td></tr>
      <tr><td>2,053 MB</td><td>~8</td><td>2,120.8 MB</td><td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:28%"></div></div></td></tr>
      <tr><td>2,587 MB</td><td>~10</td><td>2,622.8 MB</td><td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:35%"></div></div></td></tr>
      <tr><td>3,077 MB</td><td>~13</td><td>3,112.8 MB</td><td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:42%"></div></div></td></tr>
      <tr><td>3,600 MB</td><td>~17</td><td>3,662.8 MB</td><td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:49%"></div></div></td></tr>
      <tr><td>4,135 MB</td><td>~20</td><td>4,169.9 MB</td><td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:56%"></div></div></td></tr>
      <tr><td>4,626 MB</td><td>~23</td><td>4,660.8 MB</td><td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:62%"></div></div></td></tr>
      <tr><td>5,160 MB</td><td>~26</td><td>5,195.1 MB</td><td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:69%"></div></div></td></tr>
      <tr><td>5,651 MB</td><td>~29</td><td>5,686.8 MB</td><td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:76%"></div></div></td></tr>
      <tr><td>6,185 MB</td><td>~32</td><td>6,220.2 MB</td><td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:83%"></div></div></td></tr>
      <tr><td>6,676 MB</td><td>~35</td><td>6,712.8 MB</td><td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:89%"></div></div></td></tr>
      <tr><td>7,181 MB</td><td>~39</td><td>7,246.8 MB</td><td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:96%"></div></div></td></tr>
      <tr><td>7,689 MB ✕</td><td>~42</td><td>7,741.8 MB</td><td class="bar-cell"><div class="bar-bg"><div class="bar-fill" style="width:100%"></div></div></td></tr>
    </tbody>
  </table>

  <pre><span class="e">read-7689MB tensor=blk.42.attn_output.weight   RSS=7741.8 MB
[silence]</span></pre>
</div>

<hr class="divider">

<!-- Phase 12: OOM -->
<div class="phase">
  <div class="phase-header">
    <span class="phase-num">12</span>
    <span class="phase-title">OOM kill</span>
    <span class="phase-badge badge-oom">SIGKILL</span>
  </div>

  <p>
    The process stops with no further output. The kernel OOM killer sees the container hit 16 GB, picks the biggest process, 
    and kills it with <code>SIGKILL</code>. SIGKILL can't be caught, so no cleanup code runs, no final log lines appear.
  </p>

  <div class="summary-grid">
    <div class="summary-card">
      <div class="s-label">Weights loaded</div>
      <div class="s-val">~7.7 GB</div>
      <div class="s-desc">layers 0–42 of 80</div>
    </div>
    <div class="summary-card">
      <div class="s-label">KV cache</div>
      <div class="s-val">1.28 GB</div>
      <div class="s-desc">4096 cells · 80 layers</div>
    </div>
    <div class="summary-card">
      <div class="s-label">Compute scratch</div>
      <div class="s-val">282 MB</div>
      <div class="s-desc">CPU compute buffer</div>
    </div>
    <div class="summary-card">
      <div class="s-label">OS overhead</div>
      <div class="s-val">~200 MB</div>
      <div class="s-desc">process + runtime</div>
    </div>
    <div class="summary-card highlight">
      <div class="s-label">Total RSS</div>
      <div class="s-val">~9.5 GB</div>
      <div class="s-desc">virtual reservation: 15.3 GB</div>
    </div>
  </div>

  <div class="note danger">
    The virtual reservation was 15.3 GB, and the OS was already starting to commit those pages. The container's 16 GB limit was hit.
  </div>
</div>

</body>
</html>