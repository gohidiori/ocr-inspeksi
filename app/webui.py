WEBUI_HTML = r"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>OCR Inspeksi Conveyor & Mining Equipment</title>
<style>
  :root{--bg:#0f1923;--card:#182230;--accent:#00c2a4;--text:#e0e8f0;--muted:#8899aa;--border:#263040;--danger:#ff5c5c;--warn:#f0a000}
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--text);min-height:100vh;display:flex;flex-direction:column;align-items:center;padding:20px}
  .header{text-align:center;margin:30px 0 20px}
  .header h1{font-size:1.8rem;color:var(--accent);margin-bottom:6px}
  .header p{color:var(--muted);font-size:.9rem}
  .container{width:100%;max-width:900px;display:flex;gap:20px;flex-wrap:wrap}
  @media(max-width:768px){.container{flex-direction:column}}
  .panel{flex:1;min-width:300px;background:var(--card);border-radius:12px;border:1px solid var(--border);padding:24px}
  .panel h2{font-size:1.1rem;color:var(--accent);margin-bottom:16px;padding-bottom:10px;border-bottom:2px solid var(--border)}
  .dropzone{border:2px dashed var(--border);border-radius:10px;padding:48px 24px;text-align:center;cursor:pointer;transition:all .2s;margin-bottom:16px}
  .dropzone:hover,.dropzone.dragover{border-color:var(--accent);background:rgba(0,194,164,.05)}
  .dropzone p{color:var(--muted);font-size:.9rem}.dropzone svg{margin-bottom:10px}
  .dropzone img{max-width:100%;max-height:240px;border-radius:8px;margin-top:10px}
  input[type=file]{display:none}
  .hint-row{display:flex;gap:8px;margin-bottom:16px;flex-wrap:wrap}
  .hint-row select{flex:1;padding:10px 12px;background:var(--bg);color:var(--text);border:1px solid var(--border);border-radius:8px;font-size:.9rem;min-width:160px}
  button{width:100%;padding:12px;background:var(--accent);color:#000;border:none;border-radius:8px;font-size:.95rem;font-weight:600;cursor:pointer;transition:opacity .2s}
  button:hover{opacity:.85}button:disabled{opacity:.4;cursor:not-allowed}
  .spinner{display:none;width:20px;height:20px;border:2px solid var(--border);border-top-color:var(--accent);border-radius:50%;animation:spin .6s linear infinite;margin:10px auto}
  .spinner.active{display:block}@keyframes spin{to{transform:rotate(360deg)}}
  .result{display:none}
  .result.active{display:block}
  .status-badge{display:inline-block;padding:4px 12px;border-radius:20px;font-size:.78rem;font-weight:600;margin-bottom:14px}
  .status-badge.ok{background:rgba(0,194,164,.15);color:var(--accent)}
  .status-badge.review{background:rgba(240,160,0,.15);color:var(--warn)}
  .field-grid{display:grid;grid-template-columns:1fr 2fr;gap:8px 14px;margin-bottom:16px}
  .field-grid dt{color:var(--muted);font-size:.85rem;font-weight:600}
  .field-grid dd{font-size:.9rem;word-break:break-word}
  .warning-box{background:rgba(240,160,0,.08);border:1px solid rgba(240,160,0,.2);border-radius:8px;padding:10px 14px;margin-top:12px;font-size:.82rem;color:var(--warn)}
  .error-box{background:rgba(255,92,92,.08);border:1px solid rgba(255,92,92,.2);border-radius:8px;padding:10px 14px;margin-top:12px;font-size:.82rem;color:var(--danger)}
  .meta-row{display:flex;justify-content:space-between;color:var(--muted);font-size:.8rem;margin-top:8px}
  .footer{text-align:center;color:var(--muted);font-size:.75rem;margin:30px 0 10px}
  .footer a{color:var(--accent)}
  .mode-badge{background:rgba(240,160,0,.15);color:var(--warn);padding:3px 10px;border-radius:12px;font-size:.7rem;margin-left:8px}
  .preview-img{margin-top:10px;display:none}
  .preview-img.active{display:block}
  .clear-preview{font-size:.8rem;color:var(--accent);cursor:pointer;margin-top:4px;display:none}
  .clear-preview.active{display:inline-block}
</style>
</head>
<body>
<div class="header">
  <h1>OCR Inspeksi Conveyor & Mining Equipment</h1>
  <p>Upload foto inspeksi untuk ekstraksi otomatis</p>
</div>
<div class="container">
  <div class="panel">
    <h2>Upload Foto</h2>
    <div class="dropzone" id="dropzone">
      <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#00c2a4" stroke-width="1.5">
        <rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1.5"/>
        <path d="m21 15-5-5L5 21"/>
      </svg>
      <p>Klik atau drag foto di sini</p>
      <div class="preview-img" id="previewContainer">
        <img id="preview" alt="Preview">
        <div class="clear-preview" id="clearPreview">Hapus foto</div>
      </div>
    </div>
    <input type="file" id="fileInput" accept="image/*">
    <div class="hint-row">
      <select id="hintSelect">
        <option value="">-- Pilih Tipe Equipment (optional) --</option>
        <option value="conveyor">Conveyor</option>
        <option value="crusher">Crusher</option>
        <option value="hauler">Hauler</option>
        <option value="excavator">Excavator</option>
        <option value="belt">Belt Maintenance</option>
      </select>
    </div>
    <button id="processBtn" disabled>Proses OCR</button>
    <div class="spinner" id="spinner"></div>
    <div class="error-box" id="errorBox" style="display:none"></div>
    <div class="meta-row" id="modeIndicator">Mode: loading...</div>
  </div>
  <div class="panel">
    <h2>Hasil OCR</h2>
    <div id="emptyState" style="color:var(--muted);text-align:center;padding:30px 0;font-size:.9rem">
      Upload foto dan klik Proses untuk melihat hasil
    </div>
    <div class="result" id="resultArea">
      <span class="status-badge" id="statusBadge"></span>
      <dl class="field-grid" id="fieldGrid"></dl>
      <div class="warning-box" id="warningBox" style="display:none"></div>
      <div class="meta-row" id="resultMeta"></div>
    </div>
  </div>
</div>
<div class="footer">
  OCR Inspeksi v0.1.0 &mdash; <a href="/docs" target="_blank">API Docs</a> &middot; <a href="/health" target="_blank">Health Check</a>
</div>
<script>
const DZ=document.getElementById('dropzone'),FI=document.getElementById('fileInput'),
      PR=document.getElementById('preview'),PC=document.getElementById('previewContainer'),
      CP=document.getElementById('clearPreview'),PB=document.getElementById('processBtn'),
      SP=document.getElementById('spinner'),HS=document.getElementById('hintSelect'),
      ES=document.getElementById('emptyState'),RA=document.getElementById('resultArea'),
      SB=document.getElementById('statusBadge'),FG=document.getElementById('fieldGrid'),
      WB=document.getElementById('warningBox'),RM=document.getElementById('resultMeta'),
      EB=document.getElementById('errorBox'),MI=document.getElementById('modeIndicator');
let file=null;

fetch('/health').then(r=>r.json()).then(h=>{MI.textContent='Mode: '+(h.vllm=='ok'?'VLM (vLLM)':'Demo (PaddleOCR)');}).catch(()=>{MI.textContent='Mode: offline';});

DZ.addEventListener('click',()=>FI.click());
DZ.addEventListener('dragover',e=>{e.preventDefault();DZ.classList.add('dragover');});
DZ.addEventListener('dragleave',()=>DZ.classList.remove('dragover'));
DZ.addEventListener('drop',e=>{e.preventDefault();DZ.classList.remove('dragover');handleFile(e.dataTransfer.files[0]);});
FI.addEventListener('change',()=>{if(FI.files[0])handleFile(FI.files[0]);});
CP.addEventListener('click',()=>{file=null;PR.src='';PC.classList.remove('active');CP.classList.remove('active');PB.disabled=true;});
function handleFile(f){file=f;const r=new FileReader();r.onload=e=>{PR.src=e.target.result;PC.classList.add('active');CP.classList.add('active');PB.disabled=false;};r.readAsDataURL(f);}

PB.addEventListener('click',async()=>{if(!file)return;
  PB.disabled=true;SP.classList.add('active');EB.style.display='none';
  const fd=new FormData();fd.append('file',file);fd.append('hint',HS.value);
  try{
    const r=await fetch('/ocr/upload',{method:'POST',body:fd});
    if(!r.ok)throw new Error((await r.json()).detail||'Server error');
    const d=await r.json();showResult(d);
  }catch(e){EB.style.display='block';EB.textContent='Error: '+e.message;}
  SP.classList.remove('active');PB.disabled=false;
});

function showResult(d){
  ES.style.display='none';RA.classList.add('active');
  SB.textContent=d.needs_human_review?'Perlu Review Manual':'OK - Confidence '+Math.round(d.confidence*100)+'%';
  SB.className='status-badge '+(d.needs_human_review?'review':'ok');
  const f=d.fields;
  let html='';
  const pairs=[
    ['Jenis',f.jenis],['Jalur',f.jalur],['Area',f.area],
    ['Lokasi',f.lokasi],['Keterangan',f.keterangan],
    ['Pengukuran',f.pengukuran&&Object.keys(f.pengukuran.raw||{}).length?Object.entries(f.pengukuran.raw).map(([k,v])=>k+': '+v).join(', '):'-'],
    ['Tanggal & Jam',f.tanggal_jam||'-']
  ];
  pairs.forEach(([l,v])=>{html+=`<dt>${l}</dt><dd>${v||'-'}</dd>`;});
  FG.innerHTML=html;
  if(d.warnings&&d.warnings.length){WB.style.display='block';WB.innerHTML='<strong>Warnings:</strong><br>'+d.warnings.join('<br>');}
  else{WB.style.display='none';}
  RM.textContent='Request ID: '+d.request_id+' | Waktu: '+(d.elapsed_ms/1000).toFixed(1)+'s | Confidence: '+d.confidence;
}
</script>
</body>
</html>"""